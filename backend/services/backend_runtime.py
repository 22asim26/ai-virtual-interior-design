from __future__ import annotations

import atexit
import ctypes
import json
import os
import socket
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

project_root = Path(__file__).resolve().parents[2]
default_runtime_dir = project_root / "project_data" / "runtime"


@dataclass
class BackendRuntimeSnapshot:
    instance_id: str
    launch_source: str
    boot_mode: str
    pid: int
    host: str
    port: int
    state_path: str
    created_at: str


_SNAPSHOT: Optional[BackendRuntimeSnapshot] = None


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _runtime_dir() -> Path:
    return Path(os.environ.get("AI_DESIGNER_RUNTIME_DIR", default_runtime_dir))


def runtime_state_path() -> Path:
    return _runtime_dir() / "backend_state.json"


def current_snapshot() -> Optional[BackendRuntimeSnapshot]:
    return _SNAPSHOT


def _powershell(command: str) -> str:
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def find_listening_pid(host: str, port: int) -> Optional[int]:
    if os.name != "nt":
        return None

    command = (
        f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue "
        f"| Select-Object -ExpandProperty OwningProcess"
    )
    output = _powershell(command)
    for line in output.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)

    fallback = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    ).stdout
    needle = f":{port}"
    for line in fallback.splitlines():
        normalized = line.upper()
        if needle in line and "LISTENING" in normalized:
            parts = line.split()
            if parts and parts[-1].isdigit():
                return int(parts[-1])
    return None


def process_command_line(pid: int) -> str:
    if pid <= 0 or os.name != "nt":
        return ""
    command = (
        f'Get-CimInstance Win32_Process -Filter "ProcessId={pid}" '
        f"| Select-Object -ExpandProperty CommandLine"
    )
    return _powershell(command)


def is_app_process(pid: int) -> bool:
    command_line = process_command_line(pid).lower()
    if not command_line:
        return False
    return any(
        marker in command_line
        for marker in (
            "backend.api.app",
            "backend/api/app.py",
            "backend\\api\\app.py",
        )
    )


def read_runtime_state() -> Optional[Dict[str, Any]]:
    path = runtime_state_path()
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    handle = ctypes.windll.kernel32.OpenProcess(0x100000 | 0x1000, False, pid)
    if not handle:
        return False
    try:
        wait_result = ctypes.windll.kernel32.WaitForSingleObject(handle, 0)
        return wait_result == 0x102
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def terminate_pid(pid: int) -> None:
    if pid <= 0:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    try:
        os.kill(pid, 15)
    except OSError:
        pass


def wait_for_port_close(host: str, port: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not is_port_open(host, port):
            return True
        time.sleep(0.2)
    return not is_port_open(host, port)


def clear_runtime_state() -> None:
    path = runtime_state_path()
    if not path.is_file():
        return

    try:
        current_state = read_runtime_state()
        if current_state and _SNAPSHOT and int(current_state.get("pid", -1)) != _SNAPSHOT.pid:
            return
        path.unlink()
    except FileNotFoundError:
        pass


def write_runtime_state(snapshot: BackendRuntimeSnapshot) -> None:
    path = runtime_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(snapshot), handle, indent=2)


def prepare_runtime(host: str, port: int) -> BackendRuntimeSnapshot:
    global _SNAPSHOT

    existing = read_runtime_state()
    restarted = False

    existing_pid = int(existing.get("pid", 0) or 0) if existing else 0
    listening_pid = find_listening_pid(host, port)

    if existing_pid and is_pid_alive(existing_pid) and is_app_process(existing_pid):
        restarted = True
        terminate_pid(existing_pid)
        wait_for_port_close(host, port, timeout=12.0)
    elif listening_pid and is_pid_alive(listening_pid) and is_app_process(listening_pid):
        restarted = True
        terminate_pid(listening_pid)
        wait_for_port_close(host, port, timeout=12.0)
    elif is_port_open(host, port):
        clear_runtime_state()
        raise RuntimeError(f"Port {port} is already in use by a non-app process.")

    if existing and not is_port_open(host, port):
        clear_runtime_state()

    snapshot = BackendRuntimeSnapshot(
        instance_id=uuid.uuid4().hex,
        launch_source=os.environ.get("AI_DESIGNER_LAUNCH_SOURCE", "direct"),
        boot_mode="restarted" if restarted else "fresh",
        pid=os.getpid(),
        host=host,
        port=port,
        state_path=str(runtime_state_path()),
        created_at=_timestamp(),
    )
    _SNAPSHOT = snapshot
    write_runtime_state(snapshot)
    atexit.register(clear_runtime_state)
    return snapshot
