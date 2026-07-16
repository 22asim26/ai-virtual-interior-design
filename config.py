"""Configuration constants for the AI Interior & Exterior Design application."""

import os
import re
from typing import Dict, Iterable, Optional, Tuple


def _get_base_dir() -> str:
    """Return the absolute path to the root of the ai_designer package."""
    return os.path.dirname(os.path.abspath(__file__))


# Base directory of the ai_designer package
BASE_DIR = _get_base_dir()

# Directory where design projects are stored.  Each project gets its own
# subdirectory within this folder.  The project_manager module ensures
# directories are created on demand.
PROJECT_DATA_DIR = os.path.join(BASE_DIR, "project_data")

# Directory where AI model weights should be placed by the user.  These
# directories are intentionally left empty in the repository because of
# licensing and file size restrictions.  Users must download models
# (e.g. Stable Diffusion inpainting, TinyLLaMA) separately and drop them
# into the appropriate subfolders within this directory.  See the
# README.md for guidance on where to obtain the models.
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODELS_ENV_PATH = os.path.join(MODELS_DIR, ".env")
# Directory where reusable local assets are stored by design type.
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


def _read_env_file(path: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not os.path.isfile(path):
        return values
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


MODELS_ENV = _read_env_file(MODELS_ENV_PATH)


def _get_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name) or MODELS_ENV.get(name)
        if value:
            return value
    return None


def _split_env_list(value: Optional[str]) -> Tuple[str, ...]:
    if not value:
        return ()
    items = []
    for chunk in re.split(r"[\n,;]+", value):
        candidate = chunk.strip()
        if candidate and candidate not in items:
            items.append(candidate)
    return tuple(items)


def _collect_openrouter_chat_models() -> Tuple[str, ...]:
    ordered: list[str] = []
    sources = [
        _split_env_list(_get_env("OPENROUTER_CHAT_MODELS", "OPENROUTER_FREE_CHAT_MODELS")),
    ]
    for suffix in ("", "_2", "_3", "_4"):
        sources.append(_split_env_list(_get_env(f"OPENROUTER_CHAT_MODEL{suffix}", f"CHAT_MODEL{suffix}")))
        sources.append(_split_env_list(_get_env(f"OPENROUTER_FREE_CHAT_MODEL{suffix}")))
    for values in sources:
        for model in values:
            normalized = model.strip()
            if not normalized:
                continue
            lowered = normalized.lower()
            if ":free" not in lowered and "free" not in lowered:
                continue
            if normalized not in ordered:
                ordered.append(normalized)
    fallback_models = [
        "meta-llama/llama-3.3-70b-instruct:free",
        "meta-llama/llama-3.1-8b-instruct:free",
        "google/gemma-2-9b-it:free",
    ]
    for model in fallback_models:
        if model not in ordered:
            ordered.append(model)
    if "openrouter/free" in ordered:
        ordered = [model for model in ordered if model != "openrouter/free"] + ["openrouter/free"]
    return tuple(ordered)


def _collect_gemini_chat_models() -> Tuple[str, ...]:
    ordered: list[str] = []
    sources = [
        _split_env_list(_get_env("GEMINI_CHAT_MODELS", "GEMINI_MODELS")),
    ]
    for suffix in ("", "_2", "_3", "_4"):
        sources.append(_split_env_list(_get_env(f"GEMINI_CHAT_MODEL{suffix}", f"GEMINI_MODEL{suffix}")))
    for values in sources:
        for model in values:
            normalized = model.strip()
            if normalized and normalized not in ordered:
                ordered.append(normalized)
    if not ordered:
        ordered.append("gemini-2.5-flash")
    return tuple(ordered)


def _resolve_model_dir(
    preferred_names: Iterable[str],
    allow_any_config: bool = False,
    required_marker_file: Optional[str] = None,
) -> Optional[str]:
    if not os.path.isdir(MODELS_DIR):
        return None
    for name in preferred_names:
        candidate = os.path.join(MODELS_DIR, name)
        if os.path.isdir(candidate) and (
            required_marker_file is None or os.path.isfile(os.path.join(candidate, required_marker_file))
        ):
            return candidate
    if allow_any_config:
        for entry in sorted(os.listdir(MODELS_DIR)):
            candidate = os.path.join(MODELS_DIR, entry)
            if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "config.json")):
                return candidate
    if required_marker_file is not None:
        for entry in sorted(os.listdir(MODELS_DIR)):
            candidate = os.path.join(MODELS_DIR, entry)
            if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, required_marker_file)):
                return candidate
    return None


CHAT_MODEL_DIR = _resolve_model_dir(
    (
        "tinyllama",
        "TinyLlama-1.1B-Chat-v1.0",
        "TinyLlama-1.1B-intermediate-step-1431k-3T",
    ),
    allow_any_config=True,
)

IMAGE_MODEL_DIR = _resolve_model_dir(
    (
        "stable-diffusion",
        "stable-diffusion-inpainting",
        "sd-inpainting",
    ),
    required_marker_file="model_index.json",
)

OPENROUTER_API_KEY = _get_env("OPENROUTER_API_KEY", "OR_KEY")
OPENROUTER_CHAT_MODEL = _get_env("OPENROUTER_CHAT_MODEL", "CHAT_MODEL")
OPENROUTER_CHAT_MODELS = _collect_openrouter_chat_models()


def _get_remove_bg_api_keys() -> Tuple[str, ...]:
    values: list[str] = []
    key_sets = [
        ("REMOVE_BG_API_KEY", "REMOVEBG_API_KEY"),
        ("REMOVE_BG_API_KEY_2", "REMOVEBG_API_KEY_2"),
        ("REMOVE_BG_API_KEY_3", "REMOVEBG_API_KEY_3"),
        ("REMOVE_BG_API_KEY_4", "REMOVEBG_API_KEY_4"),
    ]
    for names in key_sets:
        value = _get_env(*names)
        if value and value not in values:
            values.append(value)
    return tuple(values)


REMOVE_BG_API_KEYS = _get_remove_bg_api_keys()
REMOVE_BG_API_KEY = REMOVE_BG_API_KEYS[0] if REMOVE_BG_API_KEYS else None


def _get_huggingface_api_keys() -> tuple[str, ...]:
    values: list[str] = []
    for suffix in ("", "_2", "_3", "_4"):
        for names in (
            (f"HUGGINGFACE_API_KEY{suffix}",),
            (f"HF_KEY{suffix}",),
            (f"HF_TOKEN{suffix}",),
            (f"HUGGINGFACEHUB_API_TOKEN{suffix}",),
        ):
            value = _get_env(*names)
            if value and value not in values:
                values.append(value)
    return tuple(values)


HUGGINGFACE_API_KEYS = _get_huggingface_api_keys()
HUGGINGFACE_API_KEY = HUGGINGFACE_API_KEYS[0] if HUGGINGFACE_API_KEYS else _get_env("HUGGINGFACE_API_KEY", "HF_KEY", "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN")
HUGGINGFACE_IMAGE_MODEL = _get_env("HUGGINGFACE_IMAGE_MODEL", "IMAGE_MODEL")
HUGGINGFACE_INPAINT_MODEL = _get_env("HUGGINGFACE_INPAINT_MODEL", "INPAINT_MODEL")
HUGGINGFACE_IMAGE_PROVIDER = _get_env("HUGGINGFACE_IMAGE_PROVIDER", "HF_IMAGE_PROVIDER") or "auto"
HUGGINGFACE_INPAINT_PROVIDER = _get_env("HUGGINGFACE_INPAINT_PROVIDER", "HF_INPAINT_PROVIDER") or "auto"
GEMINI_API_KEYS = tuple(
    value
    for value in (
        _get_env("GEMINI_API", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        _get_env("GEMINI_API_2", "GEMINI_API_KEY_2", "GOOGLE_API_KEY_2"),
    )
    if value
)
GEMINI_CHAT_MODEL = _get_env("GEMINI_CHAT_MODEL", "GEMINI_MODEL") or "gemini-2.5-flash"
GEMINI_CHAT_MODELS = _collect_gemini_chat_models()
GEMINI_IMAGE_MODEL = _get_env("GEMINI_IMAGE_MODEL") or "gemini-3.1-flash-image"
GEMINI_PRO_IMAGE_MODEL = _get_env("GEMINI_PRO_IMAGE_MODEL") or "gemini-3-pro-image"
DEFAULT_HUGGINGFACE_IMAGE_MODEL = (
    _get_env("DEFAULT_HUGGINGFACE_IMAGE_MODEL", "HF_DEFAULT_IMAGE_MODEL") or "black-forest-labs/FLUX.1-schnell"
)
DEFAULT_HUGGINGFACE_INPAINT_MODEL = (
    _get_env("DEFAULT_HUGGINGFACE_INPAINT_MODEL", "HF_DEFAULT_INPAINT_MODEL") or "black-forest-labs/FLUX.1-Kontext-dev"
)
IOPAINT_COMMAND = _get_env("IOPAINT_COMMAND")
IOPAINT_REMOVE_MODEL = _get_env("IOPAINT_REMOVE_MODEL") or "lama"
IOPAINT_DEVICE = _get_env("IOPAINT_DEVICE") or "cpu"
IOPAINT_MODEL_DIR = _get_env("IOPAINT_MODEL_DIR")

USE_GEMINI_CHAT = bool(GEMINI_API_KEYS and GEMINI_CHAT_MODELS)
USE_OPENROUTER_CHAT = bool(OPENROUTER_API_KEY and OPENROUTER_CHAT_MODELS)
USE_REMOTE_CHAT = USE_GEMINI_CHAT or USE_OPENROUTER_CHAT
USE_GEMINI_IMAGE = bool(GEMINI_API_KEYS)
USE_HUGGINGFACE_IMAGE = bool(HUGGINGFACE_API_KEY)
USE_REMOTE_IMAGE = USE_HUGGINGFACE_IMAGE
USE_REMOTE_INPAINT = USE_HUGGINGFACE_IMAGE
USE_REMOVE_BG = bool(REMOVE_BG_API_KEYS)

# Set AI_DESIGNER_FORCE_DEMO=1 to force placeholder generation and chat.
DEMO_MODE = os.environ.get("AI_DESIGNER_FORCE_DEMO", "0") == "1"
CHAT_DEMO_MODE = DEMO_MODE or (not USE_REMOTE_CHAT and CHAT_MODEL_DIR is None)
IMAGE_DEMO_MODE = DEMO_MODE or (not USE_REMOTE_IMAGE and not USE_REMOTE_INPAINT and IMAGE_MODEL_DIR is None)

__all__ = [
    "BASE_DIR",
    "PROJECT_DATA_DIR",
    "MODELS_DIR",
    "MODELS_ENV_PATH",
    "ASSETS_DIR",
    "CHAT_MODEL_DIR",
    "IMAGE_MODEL_DIR",
    "OPENROUTER_API_KEY",
    "OPENROUTER_CHAT_MODEL",
    "OPENROUTER_CHAT_MODELS",
    "USE_OPENROUTER_CHAT",
    "REMOVE_BG_API_KEYS",
    "REMOVE_BG_API_KEY",
    "HUGGINGFACE_API_KEYS",
    "HUGGINGFACE_API_KEY",
    "HUGGINGFACE_IMAGE_MODEL",
    "HUGGINGFACE_INPAINT_MODEL",
    "HUGGINGFACE_IMAGE_PROVIDER",
    "HUGGINGFACE_INPAINT_PROVIDER",
    "GEMINI_API_KEYS",
    "GEMINI_CHAT_MODEL",
    "GEMINI_CHAT_MODELS",
    "GEMINI_IMAGE_MODEL",
    "GEMINI_PRO_IMAGE_MODEL",
    "DEFAULT_HUGGINGFACE_IMAGE_MODEL",
    "DEFAULT_HUGGINGFACE_INPAINT_MODEL",
    "IOPAINT_COMMAND",
    "IOPAINT_REMOVE_MODEL",
    "IOPAINT_DEVICE",
    "IOPAINT_MODEL_DIR",
    "USE_REMOTE_CHAT",
    "USE_GEMINI_CHAT",
    "USE_GEMINI_IMAGE",
    "USE_HUGGINGFACE_IMAGE",
    "USE_REMOTE_IMAGE",
    "USE_REMOTE_INPAINT",
    "USE_REMOVE_BG",
    "DEMO_MODE",
    "CHAT_DEMO_MODE",
    "IMAGE_DEMO_MODE",
]
