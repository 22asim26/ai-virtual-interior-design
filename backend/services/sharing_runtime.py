from __future__ import annotations

import atexit
import http.client
import json
import mimetypes
import os
import re
import socket
import subprocess
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESKTOP_DIST_DIR = PROJECT_ROOT / "desktop" / "dist"
BACKEND_LOOPBACK_PORT = int(os.environ.get("AI_DESIGNER_BACKEND_PORT", "8008") or "8008")
BACKEND_LOOPBACK_URL = f"http://127.0.0.1:{BACKEND_LOOPBACK_PORT}"
DEFAULT_FRONTEND_PORT = 4174
DEFAULT_BACKEND_PROXY_PORT = 8009
CLOUDFLARE_REGEX = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


def _pick_free_port(preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("0.0.0.0", preferred_port))
            return preferred_port
        except OSError:
            probe.bind(("0.0.0.0", 0))
            return int(probe.getsockname()[1])


def _local_ip() -> Optional[str]:
    try:
        for _, _, _, _, sockaddr in socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET):
            ip = sockaddr[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return None


def _resolve_cloudflared_command() -> Optional[str]:
    candidates = []

    explicit_path = os.environ.get("CLOUDFLARED_PATH")
    if explicit_path:
        candidates.append(explicit_path)

    if os.name == "nt":
        where_result = subprocess.run(
            ["where.exe", "cloudflared"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if where_result.returncode == 0:
            candidates.extend(line.strip() for line in where_result.stdout.splitlines() if line.strip())

    candidates.extend(
        [
            "cloudflared",
            r"D:\projects\ai_designer\Cloudflared\cloudflared.exe",
            r"C:\Program Files\cloudflared\cloudflared.exe",
            r"C:\ProgramData\chocolatey\bin\cloudflared.exe",
        ]
    )

    seen = set()
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized in seen:
            continue
        seen.add(normalized)

        if candidate != "cloudflared" and not Path(candidate).exists():
            continue

        result = subprocess.run(
            [candidate, "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return candidate
    return None


@dataclass
class TunnelSnapshot:
    process: Optional[subprocess.Popen[str]] = None
    url: Optional[str] = None
    error: Optional[str] = None
    pending: bool = False
    stopping: bool = False


class _FrontendShareHandler(BaseHTTPRequestHandler):
    server_version = "AiDesignerFrontendShare/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    @property
    def runtime(self) -> "SharingRuntime":
        return self.server.runtime  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        request_path = urlsplit(self.path).path or "/"
        if request_path == "/desktop-runtime-config.json":
            payload = json.dumps({"backendBaseUrl": self.runtime.browser_backend_base_url()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if request_path == "/":
            file_path = (DESKTOP_DIST_DIR / "index.html").resolve()
        else:
            file_path = (DESKTOP_DIST_DIR / request_path.lstrip("/")).resolve()
        if not str(file_path).startswith(str(DESKTOP_DIST_DIR.resolve())) or not file_path.exists() or file_path.is_dir():
            file_path = DESKTOP_DIST_DIR / "index.html"

        if not file_path.exists():
            self.send_error(404, "Frontend build not found.")
            return

        content = file_path.read_bytes()
        content_type, _ = mimetypes.guess_type(str(file_path))
        self.send_response(200)
        self.send_header("Content-Type", content_type or "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-cache" if file_path.name == "index.html" else "public, max-age=31536000, immutable")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


class _BackendProxyHandler(BaseHTTPRequestHandler):
    server_version = "AiDesignerBackendProxy/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        self._forward()

    def do_POST(self) -> None:  # noqa: N802
        self._forward()

    def do_DELETE(self) -> None:  # noqa: N802
        self._forward()

    def do_PUT(self) -> None:  # noqa: N802
        self._forward()

    def do_PATCH(self) -> None:  # noqa: N802
        self._forward()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._forward()

    def _forward(self) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", BACKEND_LOOPBACK_PORT, timeout=120)
        try:
            content_length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_length) if content_length > 0 else None
            headers = {key: value for key, value in self.headers.items() if key.lower() not in HOP_BY_HOP_HEADERS}
            headers["Host"] = f"127.0.0.1:{BACKEND_LOOPBACK_PORT}"
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            payload = response.read()

            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() in HOP_BY_HOP_HEADERS:
                    continue
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)
        except Exception as exc:  # pragma: no cover - runtime path
            payload = json.dumps({"detail": f"Backend proxy failed: {exc}"}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        finally:
            connection.close()


class SharingRuntime:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cloudflared_command = _resolve_cloudflared_command()
        self._settings: Dict[str, bool] = {
            "frontendLocalEnabled": False,
            "frontendTunnelEnabled": False,
            "backendLocalEnabled": False,
            "backendTunnelEnabled": False,
        }
        self._frontend_server: Optional[ThreadingHTTPServer] = None
        self._frontend_thread: Optional[threading.Thread] = None
        self._frontend_port = DEFAULT_FRONTEND_PORT
        self._backend_server: Optional[ThreadingHTTPServer] = None
        self._backend_thread: Optional[threading.Thread] = None
        self._backend_port = DEFAULT_BACKEND_PROXY_PORT
        self._tunnels = {
            "frontend": TunnelSnapshot(),
            "backend": TunnelSnapshot(),
        }
        atexit.register(self.shutdown)

    def browser_backend_base_url(self) -> str:
        with self._lock:
            if self._settings["backendTunnelEnabled"] and self._tunnels["backend"].url:
                return self._tunnels["backend"].url
            local_ip = _local_ip()
            if local_ip and (self._settings["backendLocalEnabled"] or self._settings["backendTunnelEnabled"]):
                return f"http://{local_ip}:{self._backend_port}"
            return BACKEND_LOOPBACK_URL

    def status(self) -> Dict[str, object]:
        with self._lock:
            local_ip = _local_ip()
            return {
                "available": True,
                "cloudflaredAvailable": bool(self._cloudflared_command),
                "localIp": local_ip,
                "frontend": self._target_status("frontend", local_ip),
                "backend": self._target_status("backend", local_ip),
            }

    def _target_status(self, target: str, local_ip: Optional[str]) -> Dict[str, object]:
        is_frontend = target == "frontend"
        local_enabled = self._settings[f"{target}LocalEnabled"]
        tunnel_enabled = self._settings[f"{target}TunnelEnabled"]
        port = self._frontend_port if is_frontend else self._backend_port
        server_running = self._frontend_server is not None if is_frontend else self._backend_server is not None
        tunnel = self._tunnels[target]
        return {
            "localEnabled": local_enabled,
            "tunnelEnabled": tunnel_enabled,
            "running": server_running,
            "port": port,
            "localUrl": f"http://{local_ip}:{port}" if local_enabled and local_ip else None,
            "loopbackUrl": f"http://127.0.0.1:{port}",
            "tunnelUrl": tunnel.url,
            "tunnelPending": tunnel.pending,
            "error": tunnel.error,
        }

    def update(self, values: Dict[str, bool]) -> Dict[str, object]:
        with self._lock:
            for key, value in values.items():
                if key in self._settings:
                    self._settings[key] = bool(value)

            frontend_needed = self._settings["frontendLocalEnabled"] or self._settings["frontendTunnelEnabled"]
            backend_needed = self._settings["backendLocalEnabled"] or self._settings["backendTunnelEnabled"]

            if frontend_needed:
                self._ensure_frontend_server()
            else:
                self._stop_frontend_server()

            if backend_needed:
                self._ensure_backend_proxy()
            else:
                self._stop_backend_proxy()

            if self._settings["frontendTunnelEnabled"]:
                self._start_tunnel("frontend")
            else:
                self._stop_tunnel("frontend")

            if self._settings["backendTunnelEnabled"]:
                self._start_tunnel("backend")
            else:
                self._stop_tunnel("backend")

            return self.status()

    def _ensure_frontend_server(self) -> None:
        if self._frontend_server is not None:
            return
        if not (DESKTOP_DIST_DIR / "index.html").exists():
            raise RuntimeError("Frontend build is missing. Run the desktop build first.")

        self._frontend_port = _pick_free_port(DEFAULT_FRONTEND_PORT)
        server = ThreadingHTTPServer(("0.0.0.0", self._frontend_port), _FrontendShareHandler)
        server.runtime = self  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="ai-designer-frontend-share")
        thread.start()
        self._frontend_server = server
        self._frontend_thread = thread

    def _stop_frontend_server(self) -> None:
        if self._frontend_server is None:
            return
        self._frontend_server.shutdown()
        self._frontend_server.server_close()
        self._frontend_server = None
        self._frontend_thread = None

    def _ensure_backend_proxy(self) -> None:
        if self._backend_server is not None:
            return
        self._backend_port = _pick_free_port(DEFAULT_BACKEND_PROXY_PORT)
        server = ThreadingHTTPServer(("0.0.0.0", self._backend_port), _BackendProxyHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="ai-designer-backend-share")
        thread.start()
        self._backend_server = server
        self._backend_thread = thread

    def _stop_backend_proxy(self) -> None:
        if self._backend_server is None:
            return
        self._backend_server.shutdown()
        self._backend_server.server_close()
        self._backend_server = None
        self._backend_thread = None

    def _tunnel_target_url(self, target: str) -> str:
        port = self._frontend_port if target == "frontend" else self._backend_port
        return f"http://127.0.0.1:{port}"

    def _start_tunnel(self, target: str) -> None:
        tunnel = self._tunnels[target]
        if tunnel.process is not None:
            return
        if not self._cloudflared_command:
            tunnel.error = "cloudflared is not available in this environment."
            tunnel.pending = False
            return

        tunnel.url = None
        tunnel.error = None
        tunnel.pending = True
        tunnel.stopping = False

        process = subprocess.Popen(
            [self._cloudflared_command, "tunnel", "--protocol", "http2", "--url", self._tunnel_target_url(target)],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        tunnel.process = process

        def read_stream(stream_name: str) -> None:
            stream = process.stdout if stream_name == "stdout" else process.stderr
            if stream is None:
                return
            for line in stream:
                self._handle_tunnel_output(target, line.strip())

        threading.Thread(target=read_stream, args=("stdout",), daemon=True, name=f"{target}-tunnel-stdout").start()
        threading.Thread(target=read_stream, args=("stderr",), daemon=True, name=f"{target}-tunnel-stderr").start()

        def wait_for_exit() -> None:
            process.wait()
            with self._lock:
                snapshot = self._tunnels[target]
                snapshot.process = None
                snapshot.pending = False
                if snapshot.stopping:
                    snapshot.stopping = False
                    snapshot.url = None
                    snapshot.error = None
                    return
                if not snapshot.url and not snapshot.error:
                    snapshot.error = "The Cloudflare tunnel stopped before it returned a public link."

        threading.Thread(target=wait_for_exit, daemon=True, name=f"{target}-tunnel-exit").start()

    def _handle_tunnel_output(self, target: str, line: str) -> None:
        if not line:
            return
        with self._lock:
            snapshot = self._tunnels[target]
            match = CLOUDFLARE_REGEX.search(line)
            if match:
                snapshot.url = match.group(0)
                snapshot.error = None
                snapshot.pending = False
                return
            if "error" in line.lower() and not snapshot.url:
                snapshot.error = line
                snapshot.pending = False

    def _stop_tunnel(self, target: str) -> None:
        snapshot = self._tunnels[target]
        snapshot.url = None
        snapshot.error = None
        snapshot.pending = False
        snapshot.stopping = True

        process = snapshot.process
        snapshot.process = None
        if process is None:
            snapshot.stopping = False
            return

        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except Exception:
                pass
        finally:
            snapshot.stopping = False

    def shutdown(self) -> None:
        with self._lock:
            self._stop_tunnel("frontend")
            self._stop_tunnel("backend")
            self._stop_frontend_server()
            self._stop_backend_proxy()


sharing_runtime = SharingRuntime()
