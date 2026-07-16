"""Image generation and editing utilities for the design application.

This module encapsulates all heavy-lifting related to AI image synthesis
and inpainting.  Functions here are designed to be executed in a separate
process via ``multiprocessing`` so that loading large models does not
affect the main application's memory footprint.  When running in demo
mode the functions fall back to lightweight placeholders that avoid
loading any machine learning models.

To use these functions in your application, import them and call via
``run_in_process`` to ensure they execute in their own process.  Each
function returns its result (or raises an exception) through a
``multiprocessing.Queue``.  See ``run_in_process`` for details.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from io import BytesIO
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from queue import Empty

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from PIL import ImageColor
import requests

import config

torch = None  # type: ignore
diffusers = None  # type: ignore
IMAGE_IMPORT_ERROR: Optional[str] = None
HF_CLIENT_IMPORT_ERROR: Optional[str] = None
GEMINI_CLIENT_IMPORT_ERROR: Optional[str] = None
REMOVAL_KEYWORDS = {
    "remove",
    "delete",
    "erase",
    "clear",
    "clean",
    "without",
    "hide",
}
ADDITION_KEYWORDS = {
    "add",
    "place",
    "insert",
    "put",
    "replace",
    "install",
    "decorate",
}
WALL_ART_KEYWORDS = {
    "painting",
    "picture",
    "poster",
    "canvas",
    "artwork",
    "wall art",
    "framed art",
    "photo frame",
    "portrait",
}
EDIT_MODE_REMOVE = "remove"
EDIT_MODE_REPLACE = "replace"
EDIT_MODE_RECOLOR = "recolor"
VALID_EDIT_MODES = {EDIT_MODE_REMOVE, EDIT_MODE_REPLACE, EDIT_MODE_RECOLOR}


def _iter_huggingface_api_keys() -> Tuple[str, ...]:
    keys = getattr(config, "HUGGINGFACE_API_KEYS", ())
    if keys:
        return tuple(key for key in keys if key)
    fallback = getattr(config, "HUGGINGFACE_API_KEY", None)
    return (fallback,) if fallback else ()


def _resolve_local_fallback_allowed(allow_local_fallback: Optional[bool]) -> bool:
    if allow_local_fallback is not None:
        return allow_local_fallback
    return not config.USE_REMOTE_IMAGE


def _describe_remote_error(exc: Exception) -> str:
    pieces = [type(exc).__name__]
    message = str(exc).strip()
    if message:
        pieces.append(message)
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code:
        pieces.append(f"status={status_code}")
    detail = " | ".join(piece for piece in pieces if piece)
    return detail or "Unknown remote provider error"


def _load_image_dependencies() -> Tuple[Any, Any, Optional[str]]:
    global torch, diffusers, IMAGE_IMPORT_ERROR
    if torch is not None and diffusers is not None:
        return torch, diffusers, IMAGE_IMPORT_ERROR
    try:
        import huggingface_hub as _huggingface_hub  # type: ignore
        if not hasattr(_huggingface_hub, "cached_download") and hasattr(_huggingface_hub, "hf_hub_download"):
            _huggingface_hub.cached_download = _huggingface_hub.hf_hub_download  # type: ignore[attr-defined]
        import torch as _torch  # type: ignore
        import diffusers as _diffusers  # type: ignore
    except Exception as exc:
        IMAGE_IMPORT_ERROR = str(exc)
        return None, None, IMAGE_IMPORT_ERROR
    torch = _torch
    diffusers = _diffusers
    IMAGE_IMPORT_ERROR = None
    return torch, diffusers, IMAGE_IMPORT_ERROR


def _load_hf_client() -> Tuple[Any, Optional[str]]:
    global HF_CLIENT_IMPORT_ERROR
    try:
        from huggingface_hub import InferenceClient  # type: ignore
    except Exception as exc:
        HF_CLIENT_IMPORT_ERROR = str(exc)
        return None, HF_CLIENT_IMPORT_ERROR
    HF_CLIENT_IMPORT_ERROR = None
    return InferenceClient, None


def _load_gemini_client() -> Tuple[Any, Any, Optional[str]]:
    global GEMINI_CLIENT_IMPORT_ERROR
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except Exception as exc:
        GEMINI_CLIENT_IMPORT_ERROR = str(exc)
        return None, None, GEMINI_CLIENT_IMPORT_ERROR
    GEMINI_CLIENT_IMPORT_ERROR = None
    return genai, types, None


def _resolve_remote_model_candidates(preferred: Optional[str], fallback: str) -> List[str]:
    aliases = {
        "stable-diffusion-v1-5/stable-diffusion-v1-5": ["runwayml/stable-diffusion-v1-5"],
        "runwayml/stable-diffusion-v1-5": ["stable-diffusion-v1-5/stable-diffusion-v1-5"],
        "stable-diffusion-v1-5/stable-diffusion-v1-5-inpainting": ["runwayml/stable-diffusion-inpainting"],
        "stable-diffusion-v1-5/stable-diffusion-inpainting": ["runwayml/stable-diffusion-inpainting"],
        "runwayml/stable-diffusion-inpainting": ["stable-diffusion-v1-5/stable-diffusion-inpainting"],
    }
    ordered: List[str] = []
    candidates = [preferred, *(aliases.get(preferred or "", []))]
    if not preferred:
        candidates.append(fallback)
    for model_name in candidates:
        if model_name and model_name not in ordered:
            ordered.append(model_name)
    return ordered


def _resolve_gemini_model_candidates() -> List[str]:
    ordered: List[str] = []
    for model_name in (config.GEMINI_IMAGE_MODEL, config.GEMINI_PRO_IMAGE_MODEL, "gemini-2.5-flash-image"):
        if model_name and model_name not in ordered:
            ordered.append(model_name)
    return ordered


def _extract_gemini_image(response: Any) -> Image.Image:
    parts: List[Any] = []
    response_parts = getattr(response, "parts", None)
    if response_parts:
        parts.extend(response_parts)
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        candidate_parts = getattr(content, "parts", None)
        if candidate_parts:
            parts.extend(candidate_parts)
    for part in parts:
        as_image = getattr(part, "as_image", None)
        if callable(as_image):
            image = as_image()
            if image is not None:
                return image.convert("RGB")
        inline_data = getattr(part, "inline_data", None) or getattr(part, "inlineData", None)
        if inline_data is None:
            continue
        data = getattr(inline_data, "data", None)
        if data is None:
            continue
        if isinstance(data, str):
            raw = base64.b64decode(data)
        else:
            raw = bytes(data)
        return Image.open(BytesIO(raw)).convert("RGB")
    raise RuntimeError("Gemini did not return an image.")


def _generate_with_gemini(prompt: str, output_path: str, aspect_ratio: str = "2:1") -> str:
    genai, types, error = _load_gemini_client()
    if genai is None:
        raise RuntimeError(error or "Gemini image client is unavailable.")
    if not config.GEMINI_API_KEYS:
        raise RuntimeError("Gemini image generation is not configured.")
    last_error: Optional[Exception] = None
    for api_key in config.GEMINI_API_KEYS:
        client = genai.Client(api_key=api_key)
        for model_name in _resolve_gemini_model_candidates():
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt],
                    config=types.GenerateContentConfig(response_format={"image": {"aspect_ratio": aspect_ratio}}),
                )
                image = _extract_gemini_image(response)
                _save_remote_image(image, output_path)
                _mark_image_provider(output_path, "gemini")
                return output_path
            except Exception as exc:
                last_error = exc
                continue
    raise RuntimeError(f"Gemini image generation failed: {last_error}")


def _edit_with_gemini(
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
    edit_mode: str,
) -> str:
    genai, types, error = _load_gemini_client()
    if genai is None:
        raise RuntimeError(error or "Gemini image client is unavailable.")
    if not config.GEMINI_API_KEYS:
        raise RuntimeError("Gemini image editing is not configured.")
    source = Image.open(image_path).convert("RGB")
    mask = _load_mask_for_image(mask_path, source.size).convert("L")
    mask_preview = Image.new("RGB", source.size, (0, 0, 0))
    mask_preview.paste((255, 255, 255), mask=mask)
    edit_prompt, negative_prompt = _build_edit_prompts(prompt, edit_mode)
    full_prompt = (
        f"{edit_prompt}\n"
        "You are editing an interior/exterior design frame. The first image is the source frame. "
        "The second image is the mask: white pixels are the only area to change and black pixels must remain unchanged. "
        f"Avoid: {negative_prompt}. Return only the edited image, no text, labels, captions, or watermarks."
    )
    last_error: Optional[Exception] = None
    for api_key in config.GEMINI_API_KEYS:
        client = genai.Client(api_key=api_key)
        for model_name in _resolve_gemini_model_candidates():
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[full_prompt, source, mask_preview],
                    config=types.GenerateContentConfig(response_format={"image": {"aspect_ratio": f"{source.width}:{source.height}"}}),
                )
                edited = _extract_gemini_image(response)
                if edited.size != source.size:
                    edited = edited.resize(source.size, Image.Resampling.LANCZOS)
                _save_remote_image(edited, output_path, target_width=source.width, target_height=source.height)
                _mark_image_provider(output_path, "gemini")
                return output_path
            except Exception as exc:
                last_error = exc
                continue
    raise RuntimeError(f"Gemini image editing failed: {last_error}")


def _save_remote_image(
    image: Image.Image,
    output_path: str,
    target_width: int = 16,
    target_height: int = 9,
) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    _ensure_aspect_ratio(image, target_width=target_width, target_height=target_height).save(output_path)
    return output_path


def _ensure_aspect_ratio(image: Image.Image, target_width: int = 16, target_height: int = 9) -> Image.Image:
    has_alpha = "A" in image.getbands()
    if image.mode not in {"RGB", "RGBA"}:
        image = image.convert("RGBA" if has_alpha else "RGB")
    canvas = image.copy()
    width, height = canvas.size
    if width <= 0 or height <= 0:
        return canvas
    target_ratio = target_width / target_height
    current_ratio = width / height
    if abs(current_ratio - target_ratio) < 0.01:
        return canvas
    if current_ratio > target_ratio:
        new_width = max(1, int(round(height * target_ratio)))
        left = max(0, (width - new_width) // 2)
        return canvas.crop((left, 0, left + new_width, height))
    new_height = max(1, int(round(width / target_ratio)))
    top = max(0, (height - new_height) // 2)
    return canvas.crop((0, top, width, top + new_height))


def _provider_marker_path(output_path: str) -> Path:
    path = Path(output_path)
    return path.with_name(f"{path.name}.provider")


def _mark_image_provider(output_path: str, provider: str) -> None:
    try:
        _provider_marker_path(output_path).write_text(provider, encoding="utf-8")
    except Exception:
        pass


def read_image_provider(output_path: str) -> str:
    try:
        value = _provider_marker_path(output_path).read_text(encoding="utf-8").strip()
    except Exception:
        return "unknown"
    return value or "unknown"


def preferred_image_provider() -> str:
    if config.USE_GEMINI_IMAGE:
        return "gemini"
    if config.USE_HUGGINGFACE_IMAGE:
        return "huggingface"
    if config.IMAGE_MODEL_DIR:
        return "local"
    return "none"


def remove_flat_background(image: Image.Image, tolerance: int = 34) -> Image.Image:
    """Create alpha for simple product/object assets that arrive on a flat background."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba).astype(np.int16)
    corners = np.array(
        [
            arr[0, 0, :3],
            arr[0, -1, :3],
            arr[-1, 0, :3],
            arr[-1, -1, :3],
        ],
        dtype=np.int16,
    )
    bg = np.median(corners, axis=0)
    distance = np.linalg.norm(arr[..., :3] - bg, axis=2)
    alpha = np.where(distance <= tolerance, 0, arr[..., 3]).astype(np.uint8)
    arr[..., 3] = alpha
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def _iter_removebg_api_keys() -> Tuple[str, ...]:
    keys = getattr(config, "REMOVE_BG_API_KEYS", ())
    if keys:
        return tuple(key for key in keys if key)
    fallback = getattr(config, "REMOVE_BG_API_KEY", None)
    return (fallback,) if fallback else ()


def _remove_background_with_removebg(image: Image.Image, api_key: str, timeout: int = 60) -> Image.Image:
    payload = BytesIO()
    image.convert("RGBA").save(payload, format="PNG")
    response = requests.post(
        "https://api.remove.bg/v1.0/removebg",
        headers={"X-Api-Key": api_key},
        files={"image_file": ("asset.png", payload.getvalue(), "image/png")},
        data={"size": "auto"},
        timeout=timeout,
    )
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGBA")


def prepare_asset_image(image: Image.Image) -> Image.Image:
    """Normalize an imported asset and remove its background when possible."""
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    if int(alpha.min()) < 255:
        return _trim_transparent_padding(rgba)
    if config.USE_REMOVE_BG:
        for api_key in _iter_removebg_api_keys():
            try:
                return _trim_transparent_padding(_remove_background_with_removebg(rgba, api_key))
            except Exception:
                continue
    return _trim_transparent_padding(remove_flat_background(rgba))


def _trim_transparent_padding(image: Image.Image, padding: int = 8) -> Image.Image:
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    visible = np.where(alpha > 0)
    if visible[0].size == 0 or visible[1].size == 0:
        return rgba
    top = max(0, int(visible[0].min()) - padding)
    bottom = min(rgba.height, int(visible[0].max()) + padding + 1)
    left = max(0, int(visible[1].min()) - padding)
    right = min(rgba.width, int(visible[1].max()) + padding + 1)
    if right <= left or bottom <= top:
        return rgba
    return rgba.crop((left, top, right, bottom))


def generate_object_asset(prompt: str, output_path: str) -> str:
    """Generate a real object asset with the configured image model; no fake fallback."""
    asset_prompt = (
        f"{prompt}. Single interior design object, isolated product image, centered, full object visible, "
        "plain white background, no room, no wall, no text, no watermark"
    )
    InferenceClient, error = _load_hf_client()
    if InferenceClient is None:
        raise RuntimeError(error or "Hugging Face client is unavailable.")
    api_keys = _iter_huggingface_api_keys()
    if not api_keys:
        raise RuntimeError("Hugging Face image generation is not configured.")
    negative_prompt = "text, labels, watermark, room background, cropped object, duplicate object, distorted product"
    last_error: Optional[Exception] = None
    attempt_errors: List[str] = []
    provider_candidates = []
    for provider in (
        config.HUGGINGFACE_IMAGE_PROVIDER,
        "auto",
        "hf-inference",
        "fal-ai",
        "replicate",
        "together",
    ):
        if provider and provider not in provider_candidates:
            provider_candidates.append(provider)
    for provider in provider_candidates:
        for key_index, api_key in enumerate(api_keys, start=1):
            client = InferenceClient(provider=provider, api_key=api_key, timeout=60)
            for model_name in _resolve_remote_model_candidates(
                config.HUGGINGFACE_IMAGE_MODEL,
                config.DEFAULT_HUGGINGFACE_IMAGE_MODEL,
            ):
                try:
                    image = client.text_to_image(
                        prompt=asset_prompt,
                        negative_prompt=negative_prompt,
                        model=model_name,
                        width=768,
                        height=768,
                        num_inference_steps=24,
                        guidance_scale=6.0,
                    )
                    asset = prepare_asset_image(image)
                    _save_remote_image(asset, output_path, target_width=1, target_height=1)
                    _mark_image_provider(output_path, f"huggingface:{provider}")
                    return output_path
                except Exception as exc:
                    last_error = exc
                    message = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
                    attempt_errors.append(f"provider {provider}, key {key_index}, model {model_name}: {message[:220]}")
                    continue
    detail = "; ".join(attempt_errors[-12:]) if attempt_errors else str(last_error)
    raise RuntimeError(f"Remote object generation failed after {len(attempt_errors)} attempts: {detail}")


def _normalize_edit_mode(prompt: str, edit_mode: Optional[str]) -> str:
    if edit_mode in VALID_EDIT_MODES:
        return edit_mode
    return EDIT_MODE_REMOVE if _is_removal_prompt(prompt) else EDIT_MODE_REPLACE


def _resolve_denoise_strength(edit_mode: str, denoise_strength: Optional[float]) -> Optional[float]:
    if edit_mode == EDIT_MODE_REMOVE:
        return None
    if denoise_strength is None:
        denoise_strength = 0.18 if edit_mode == EDIT_MODE_RECOLOR else 0.55
    minimum = 0.05 if edit_mode == EDIT_MODE_RECOLOR else 0.25
    maximum = 0.35 if edit_mode == EDIT_MODE_RECOLOR else 0.85
    return max(minimum, min(maximum, float(denoise_strength)))


def _round_dimension(value: int, minimum: int = 64, maximum: int = 768) -> int:
    clipped = max(minimum, min(maximum, value))
    return max(8, int(round(clipped / 8) * 8))


def _get_edit_recipe(edit_mode: str, denoise_strength: Optional[float]) -> Dict[str, float | int | str | None]:
    if edit_mode == EDIT_MODE_REMOVE:
        return {
            "expand_radius": 22,
            "padding_ratio": 0.22,
            "min_padding": 48,
            "blend_radius": 10,
            "telea_radius": 5,
            "num_inference_steps": None,
            "guidance_scale": None,
            "denoise_strength": None,
            "source_kind": "telea",
        }
    if edit_mode == EDIT_MODE_RECOLOR:
        return {
            "expand_radius": 10,
            "padding_ratio": 0.14,
            "min_padding": 24,
            "blend_radius": 5,
            "telea_radius": 0,
            "num_inference_steps": 22,
            "guidance_scale": 4.0,
            "denoise_strength": _resolve_denoise_strength(edit_mode, denoise_strength),
            "source_kind": "original",
        }
    return {
        "expand_radius": 16,
        "padding_ratio": 0.18,
        "min_padding": 36,
        "blend_radius": 7,
        "telea_radius": 0,
        "num_inference_steps": 30,
        "guidance_scale": 6.0,
        "denoise_strength": _resolve_denoise_strength(edit_mode, denoise_strength),
        "source_kind": "original",
    }


def _extract_target_color(prompt: str) -> Optional[Tuple[int, int, int]]:
    lowered = prompt.lower()
    hex_match = re.search(r"#(?:[0-9a-fA-F]{6})", prompt)
    if hex_match:
        return ImageColor.getrgb(hex_match.group(0))
    color_candidates = [
        "warm beige",
        "light beige",
        "dark beige",
        "soft gray",
        "light gray",
        "dark gray",
        "off white",
        "warm white",
        "cool white",
        "charcoal",
        "navy",
        "sage green",
        "olive green",
        "forest green",
        "dusty blue",
        "sky blue",
        "terracotta",
        "sand",
        "taupe",
        "cream",
        "beige",
        "white",
        "black",
        "gray",
        "grey",
        "blue",
        "green",
        "yellow",
        "pink",
        "red",
        "brown",
    ]
    custom_map = {
        "warm beige": (206, 186, 160),
        "light beige": (220, 205, 183),
        "dark beige": (176, 150, 120),
        "soft gray": (176, 178, 182),
        "light gray": (207, 210, 214),
        "dark gray": (98, 102, 108),
        "off white": (238, 236, 229),
        "warm white": (244, 238, 228),
        "cool white": (232, 238, 244),
        "charcoal": (64, 67, 72),
        "navy": (48, 67, 109),
        "sage green": (156, 170, 145),
        "olive green": (123, 132, 82),
        "forest green": (65, 96, 71),
        "dusty blue": (128, 151, 171),
        "sky blue": (160, 198, 230),
        "terracotta": (185, 110, 83),
        "sand": (214, 196, 162),
        "taupe": (153, 133, 118),
        "cream": (244, 236, 214),
    }
    for candidate in color_candidates:
        if candidate in lowered:
            if candidate in custom_map:
                return custom_map[candidate]
            try:
                return ImageColor.getrgb(candidate.replace(" ", ""))
            except ValueError:
                continue
    return None


def _is_removal_prompt(prompt: str) -> bool:
    lowered = prompt.lower()
    has_removal = any(keyword in lowered for keyword in REMOVAL_KEYWORDS)
    has_addition = any(keyword in lowered for keyword in ADDITION_KEYWORDS)
    return has_removal and not has_addition


def _is_wall_art_prompt(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(keyword in lowered for keyword in WALL_ART_KEYWORDS)


def _wall_art_subject(prompt: str) -> str:
    subject = prompt.strip()
    replacements = [
        r"\b(add|place|insert|put|hang|make|create)\b",
        r"\b(a|an|the)\b",
        r"\b(painting|picture|poster|canvas|artwork|wall art|framed art|photo frame|portrait)\b",
        r"\b(of|with|on the wall|on wall|for the wall)\b",
    ]
    for pattern in replacements:
        subject = re.sub(pattern, " ", subject, flags=re.IGNORECASE)
    subject = re.sub(r"\s+", " ", subject).strip(" .,-")
    return subject or prompt.strip()


def _get_mask_bounding_box(
    mask_img: Image.Image,
    padding_ratio: float = 0.18,
    min_padding: int = 32,
) -> Optional[Tuple[int, int, int, int]]:
    mask_array = np.array(mask_img)
    ys, xs = np.where(mask_array > 127)
    if len(xs) == 0 or len(ys) == 0:
        return None
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    padding = max(min_padding, int(max(right - left, bottom - top) * padding_ratio))
    width, height = mask_img.size
    return (
        max(0, left - padding),
        max(0, top - padding),
        min(width, right + padding),
        min(height, bottom + padding),
    )


def _feather_mask(mask_img: Image.Image, blur_radius: int = 8) -> Image.Image:
    return mask_img.convert("L").filter(ImageFilter.GaussianBlur(radius=blur_radius))


def _expand_mask(mask_img: Image.Image, radius: int = 20) -> Image.Image:
    size = max(3, radius * 2 + 1)
    return mask_img.convert("L").filter(ImageFilter.MaxFilter(size=size))


def _load_mask_for_image(mask_path: str, image_size: Tuple[int, int]) -> Image.Image:
    mask_img = Image.open(mask_path).convert("L")
    if mask_img.size != image_size:
        mask_img = mask_img.resize(image_size, Image.Resampling.NEAREST)
    return mask_img


def _mask_covers_most_image(mask_path: str, image_size: Tuple[int, int], threshold: float = 0.65) -> bool:
    mask_img = _load_mask_for_image(mask_path, image_size)
    mask_array = np.array(mask_img, dtype=np.uint8)
    edited_ratio = float(np.count_nonzero(mask_array > 127)) / float(max(1, mask_array.size))
    return edited_ratio >= threshold


def _telea_inpaint_pil(image: Image.Image, mask_img: Image.Image, radius: int = 4) -> Image.Image:
    import cv2  # type: ignore

    original_cv = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    mask_cv = np.array(mask_img.convert("L"))
    _, mask_bin = cv2.threshold(mask_cv, 127, 255, cv2.THRESH_BINARY)
    inpainted = cv2.inpaint(original_cv, mask_bin, radius, cv2.INPAINT_TELEA)
    result = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result)


def _prepare_remote_edit_source(crop_image: Image.Image, crop_mask: Image.Image) -> Image.Image:
    base = _telea_inpaint_pil(crop_image, crop_mask, radius=4).convert("RGB")
    softened_mask = _feather_mask(crop_mask, blur_radius=10)
    blurred_base = base.filter(ImageFilter.GaussianBlur(radius=1.8))
    return Image.composite(blurred_base, base, softened_mask)


def _compose_masked_edit(
    original: Image.Image,
    edited_crop: Image.Image,
    mask_crop: Image.Image,
    crop_box: Tuple[int, int, int, int],
    blur_radius: int = 6,
) -> Image.Image:
    result = original.copy()
    original_crop = original.crop(crop_box).convert("RGB")
    normalized_mask = _feather_mask(mask_crop, blur_radius=blur_radius)
    if edited_crop.size != original_crop.size:
        edited_crop = edited_crop.resize(original_crop.size, Image.Resampling.LANCZOS)
    blended_crop = Image.composite(edited_crop.convert("RGB"), original_crop, normalized_mask)
    result.paste(blended_crop, crop_box)
    return result


def _build_edit_prompts(prompt: str, edit_mode: str) -> Tuple[str, str]:
    if edit_mode == EDIT_MODE_RECOLOR:
        return (
            f"{prompt}. Change only the color or finish inside the masked region. Preserve the original wall or surface texture, "
            "edges, lighting, shadows, reflections, perspective, and geometry. Keep every object and line outside the mask unchanged.",
            "new objects, removed objects, warped geometry, distorted edges, changed layout, texture loss, smeared paint, blurry lines",
        )
    return (
        f"{prompt}. Apply the requested add or replace edit only inside the masked region. Preserve room geometry, perspective, "
        "camera angle, scale, straight lines, shadows, materials, and all unmasked content. Return a clean photorealistic image with natural edges.",
        "warped geometry, bent lines, moved windows, changed room shell, changed camera angle, new ceiling design, ceiling fan, bed unless requested, duplicated furniture, extra objects outside the mask, distorted proportions, blurry edges, black edge noise, white speckles, cutout halos, alpha artifacts, jagged outlines, source image overlay",
    )


def _resolve_iopaint_command() -> Optional[str]:
    if config.IOPAINT_COMMAND:
        return config.IOPAINT_COMMAND
    for candidate in ("iopaint", "iopaint.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _resolve_local_inpaint_model_source(model_dir: Optional[str]) -> Optional[str]:
    if model_dir:
        return model_dir
    preferred = config.HUGGINGFACE_INPAINT_MODEL or config.DEFAULT_HUGGINGFACE_INPAINT_MODEL
    normalized_preferred = (preferred or "").lower()
    if "flux" in normalized_preferred or "kontext" in normalized_preferred:
        preferred = "runwayml/stable-diffusion-inpainting"
    candidates = _resolve_remote_model_candidates(preferred, "runwayml/stable-diffusion-inpainting")
    if "stable-diffusion-v1-5" in normalized_preferred:
        candidates = ["runwayml/stable-diffusion-inpainting", *[candidate for candidate in candidates if candidate != "runwayml/stable-diffusion-inpainting"]]
    return candidates[0] if candidates else None


def _remove_with_iopaint(image_path: str, mask_path: str, output_path: str) -> str:
    command = _resolve_iopaint_command()
    if command is None:
        raise RuntimeError("IOPaint is not installed.")

    work_dir = Path(tempfile.mkdtemp(prefix="ai_designer_iopaint_"))
    image_dir = work_dir / "images"
    output_dir = work_dir / "output"
    image_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_image = image_dir / Path(image_path).name
    source_mask = work_dir / "mask.png"
    shutil.copy2(image_path, source_image)
    shutil.copy2(mask_path, source_mask)

    command_args = [
        command,
        "run",
        f"--model={config.IOPAINT_REMOVE_MODEL}",
        f"--device={config.IOPAINT_DEVICE}",
        f"--image={image_dir}",
        f"--mask={source_mask}",
        f"--output={output_dir}",
    ]
    if config.IOPAINT_MODEL_DIR:
        command_args.append(f"--model-dir={config.IOPAINT_MODEL_DIR}")

    completed = subprocess.run(command_args, check=True, capture_output=True, text=True)
    candidates = [path for path in output_dir.rglob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    if not candidates:
        details = completed.stderr.strip() or completed.stdout.strip() or "No output file was produced."
        raise RuntimeError(f"IOPaint removal did not produce an output image. {details}")
    matched = next((path for path in candidates if path.name == source_image.name), candidates[0])
    shutil.copy2(matched, output_path)
    return output_path


def _remove_with_fallback(image_path: str, mask_path: str, output_path: str) -> str:
    original = Image.open(image_path).convert("RGB")
    recipe = _get_edit_recipe(EDIT_MODE_REMOVE, None)
    mask_img = _expand_mask(_load_mask_for_image(mask_path, original.size), radius=int(recipe["expand_radius"]))
    crop_box = _get_mask_bounding_box(
        mask_img,
        padding_ratio=float(recipe["padding_ratio"]),
        min_padding=int(recipe["min_padding"]),
    )
    if crop_box is None:
        original.save(output_path)
        return output_path
    crop_image = original.crop(crop_box).convert("RGB")
    crop_mask = mask_img.crop(crop_box).convert("L")
    repaired_crop = _telea_inpaint_pil(crop_image, crop_mask, radius=int(recipe["telea_radius"]))
    composed = _compose_masked_edit(
        original,
        repaired_crop,
        crop_mask,
        crop_box,
        blur_radius=int(recipe["blend_radius"]),
    )
    return _save_remote_image(composed, output_path, target_width=original.width, target_height=original.height)


def _recolor_masked_region(
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
    denoise_strength: Optional[float],
) -> str:
    target_color = _extract_target_color(prompt)
    if target_color is None:
        raise RuntimeError("Specify a target wall or surface color in the prompt for recolor edits.")
    original = Image.open(image_path).convert("RGB")
    mask_img = _feather_mask(_load_mask_for_image(mask_path, original.size), blur_radius=10)
    mask_array = np.array(mask_img).astype(np.float32) / 255.0
    if float(mask_array.max()) <= 0.0:
        original.save(output_path)
        return output_path
    strength = _resolve_denoise_strength(EDIT_MODE_RECOLOR, denoise_strength) or 0.18
    original_array = np.array(original).astype(np.float32)
    rgb_target = np.array(target_color, dtype=np.float32)
    luminance = np.clip(np.mean(original_array, axis=2, keepdims=True) / 255.0, 0.15, 0.95)
    normalized_target = rgb_target / max(float(np.mean(rgb_target)), 1.0)
    tinted = np.clip(normalized_target * luminance * 255.0, 0, 255)
    mix_strength = np.clip(mask_array[..., None] * (0.35 + strength * 1.25), 0.0, 0.85)
    result_array = (original_array * (1.0 - mix_strength)) + (tinted * mix_strength)
    result = Image.fromarray(result_array.astype(np.uint8), mode="RGB")
    result.save(output_path)
    return output_path


def _replace_with_remote_generation(
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
) -> str:
    InferenceClient, error = _load_hf_client()
    if InferenceClient is None:
        raise RuntimeError(error or "Hugging Face client is unavailable.")
    api_keys = _iter_huggingface_api_keys()
    if not api_keys:
        raise RuntimeError("Hugging Face image generation is not configured.")

    original = Image.open(image_path).convert("RGB")
    recipe = _get_edit_recipe(EDIT_MODE_REPLACE, None)
    mask_img = _expand_mask(_load_mask_for_image(mask_path, original.size), radius=int(recipe["expand_radius"]))
    crop_box = _get_mask_bounding_box(
        mask_img,
        padding_ratio=float(recipe["padding_ratio"]),
        min_padding=int(recipe["min_padding"]),
    )
    if crop_box is None:
        original.save(output_path)
        return output_path

    crop_mask = mask_img.crop(crop_box).convert("L")
    crop_width = crop_box[2] - crop_box[0]
    crop_height = crop_box[3] - crop_box[1]
    target_width = _round_dimension(crop_width)
    target_height = _round_dimension(crop_height)
    edit_prompt = (
        f"{prompt}. Interior design photo crop, same camera angle, same room perspective, same lighting direction, "
        "same wall, floor, ceiling, window, and opening alignment, realistic proportions, straight geometry, clean photorealistic edges, only the masked area changed."
    )
    negative_prompt = "warped geometry, bent lines, moved windows, changed room shell, changed camera angle, new ceiling design, ceiling fan, bed unless requested, extra furniture outside the target area, duplicate pillows, distortion, blur, black edge noise, white speckles, cutout halos, alpha artifacts, jagged outlines, source image overlay"
    last_error: Optional[Exception] = None
    for api_key in api_keys:
        client = InferenceClient(provider=config.HUGGINGFACE_IMAGE_PROVIDER, api_key=api_key, timeout=45)
        for model_name in _resolve_remote_model_candidates(
            config.HUGGINGFACE_IMAGE_MODEL,
            config.DEFAULT_HUGGINGFACE_IMAGE_MODEL,
        ):
            try:
                generated_crop = client.text_to_image(
                    prompt=edit_prompt,
                    negative_prompt=negative_prompt,
                    model=model_name,
                    width=target_width,
                    height=target_height,
                    num_inference_steps=16,
                    guidance_scale=4.0,
                )
                composed = _compose_masked_edit(
                    original,
                    generated_crop,
                    crop_mask,
                    crop_box,
                    blur_radius=int(recipe["blend_radius"]),
                )
                return _save_remote_image(composed, output_path, target_width=original.width, target_height=original.height)
            except Exception as exc:
                last_error = exc
                continue
    raise RuntimeError(f"Remote replace generation failed: {last_error}")


def _invoke_remote_image_edit(
    client: Any,
    source_path: str,
    model_name: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
    denoise_strength: Optional[float],
) -> Image.Image:
    request_kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "model": model_name,
        "target_size": {"width": width, "height": height},
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "negative_prompt": negative_prompt,
    }
    if denoise_strength is None:
        return client.image_to_image(source_path, **request_kwargs)
    try:
        return client.image_to_image(source_path, strength=denoise_strength, **request_kwargs)
    except Exception:
        return client.image_to_image(source_path, **request_kwargs)


def _generate_with_huggingface(
    prompt: str,
    output_path: str,
    target_width: int = 16,
    target_height: int = 9,
) -> str:
    InferenceClient, error = _load_hf_client()
    if InferenceClient is None:
        raise RuntimeError(error or "Hugging Face client is unavailable.")
    api_keys = _iter_huggingface_api_keys()
    if not api_keys:
        raise RuntimeError("Hugging Face image generation is not configured.")
    last_error: Optional[Exception] = None
    attempt_errors: List[str] = []
    provider_candidates: List[str] = []
    for provider in (
        config.HUGGINGFACE_IMAGE_PROVIDER,
        "auto",
        "hf-inference",
        "fal-ai",
        "replicate",
        "together",
    ):
        if provider and provider not in provider_candidates:
            provider_candidates.append(provider)
    model_candidates = _resolve_remote_model_candidates(
        config.HUGGINGFACE_IMAGE_MODEL,
        config.DEFAULT_HUGGINGFACE_IMAGE_MODEL,
    )
    fallback_model = config.DEFAULT_HUGGINGFACE_IMAGE_MODEL
    if fallback_model and fallback_model not in model_candidates:
        model_candidates.append(fallback_model)
    for api_key in api_keys:
        for provider in provider_candidates:
            client = InferenceClient(provider=provider, api_key=api_key, timeout=45)
            for model_name in model_candidates:
                try:
                    image = client.text_to_image(
                        prompt=prompt,
                        model=model_name,
                        width=target_width,
                        height=target_height,
                        num_inference_steps=28,
                        guidance_scale=7.5,
                    )
                    _save_remote_image(image, output_path, target_width=target_width, target_height=target_height)
                    _mark_image_provider(output_path, "huggingface")
                    return output_path
                except Exception as exc:
                    last_error = exc
                    attempt_errors.append(f"provider={provider} model={model_name} error={_describe_remote_error(exc)}")
                    continue
    summary = attempt_errors[-1] if attempt_errors else _describe_remote_error(last_error or RuntimeError("No provider attempts were made."))
    raise RuntimeError(f"Remote image generation failed: {summary}")


def _inpaint_with_huggingface(
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
    edit_mode: Optional[str] = None,
    denoise_strength: Optional[float] = None,
) -> str:
    InferenceClient, error = _load_hf_client()
    if InferenceClient is None:
        raise RuntimeError(error or "Hugging Face client is unavailable.")
    api_keys = _iter_huggingface_api_keys()
    if not api_keys:
        raise RuntimeError("Hugging Face inpainting is not configured.")
    normalized_mode = _normalize_edit_mode(prompt, edit_mode)
    if normalized_mode == EDIT_MODE_REMOVE:
        try:
            return _remove_with_iopaint(image_path, mask_path, output_path)
        except Exception:
            return _remove_with_fallback(image_path, mask_path, output_path)
    if normalized_mode == EDIT_MODE_RECOLOR:
        return _recolor_masked_region(image_path, mask_path, prompt, output_path, denoise_strength)
    original = Image.open(image_path).convert("RGB")
    if normalized_mode == EDIT_MODE_REPLACE and config.USE_REMOTE_IMAGE and not _mask_covers_most_image(mask_path, original.size):
        try:
            return _replace_with_remote_generation(image_path, mask_path, prompt, output_path)
        except Exception:
            pass

    recipe = _get_edit_recipe(normalized_mode, denoise_strength)
    mask_img = _expand_mask(_load_mask_for_image(mask_path, original.size), radius=int(recipe["expand_radius"]))
    crop_box = _get_mask_bounding_box(
        mask_img,
        padding_ratio=float(recipe["padding_ratio"]),
        min_padding=int(recipe["min_padding"]),
    )
    if crop_box is None:
        original.save(output_path)
        return output_path

    crop_image = original.crop(crop_box).convert("RGB")
    crop_mask = mask_img.crop(crop_box).convert("L")
    if recipe["source_kind"] == "telea":
        source_crop = _prepare_remote_edit_source(crop_image, crop_mask)
    else:
        source_crop = crop_image
    crop_image_path = str(Path(output_path).with_name(f"remote_edit_source_{normalized_mode}.png"))
    source_crop.save(crop_image_path)

    edit_prompt, negative_prompt = _build_edit_prompts(prompt, normalized_mode)
    last_error: Optional[Exception] = None
    for api_key in api_keys:
        client = InferenceClient(provider=config.HUGGINGFACE_INPAINT_PROVIDER, api_key=api_key, timeout=45)
        for model_name in _resolve_remote_model_candidates(
            config.HUGGINGFACE_INPAINT_MODEL,
            config.DEFAULT_HUGGINGFACE_INPAINT_MODEL,
        ):
            try:
                edited_crop = _invoke_remote_image_edit(
                    client=client,
                    source_path=crop_image_path,
                    model_name=model_name,
                    prompt=edit_prompt,
                    negative_prompt=negative_prompt,
                    width=crop_image.width,
                    height=crop_image.height,
                    num_inference_steps=int(recipe["num_inference_steps"]),
                    guidance_scale=float(recipe["guidance_scale"]),
                    denoise_strength=recipe["denoise_strength"],
                )
                composed = _compose_masked_edit(
                    original,
                    edited_crop,
                    crop_mask,
                    crop_box,
                    blur_radius=int(recipe["blend_radius"]),
                )
                _save_remote_image(composed, output_path, target_width=original.width, target_height=original.height)
                _mark_image_provider(output_path, "huggingface")
                return output_path
            except Exception as exc:
                last_error = exc
                continue
    raise RuntimeError(f"Remote inpainting failed: {last_error}")


def _run_worker(queue: Queue, func: Callable, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    try:
        func(queue, *args, **kwargs)
    except Exception as e:
        tb = traceback.format_exc()
        queue.put((False, e, tb))


def run_in_process(
    func: Callable,
    *args: Any,
    timeout_seconds: Optional[float] = 900.0,
    **kwargs: Any,
) -> Any:
    """Execute a function in a separate process and return its result.

    The target function must put its return value into the provided queue.
    Exceptions are also propagated back to the caller.  This helper
    encapsulates the boilerplate for starting a subprocess, sending
    arguments, waiting for completion, and retrieving the result or
    raising an exception.

    Args:
        func: A function that accepts a queue as its first argument and
            arbitrary additional arguments.
        *args: Positional arguments forwarded to ``func`` after the
            queue parameter.
        **kwargs: Keyword arguments forwarded to ``func``.

    Returns:
        Whatever ``func`` puts into the queue.

    Raises:
        Exception: Re-raises any exception that occurred in the subprocess.
    """
    result_queue: Queue = Queue()

    p = Process(target=_run_worker, args=(result_queue, func, args, kwargs))
    p.start()
    try:
        payload = result_queue.get(timeout=timeout_seconds) if timeout_seconds is not None else result_queue.get()
    except Empty as exc:
        if p.is_alive():
            p.terminate()
        p.join(timeout=5)
        raise TimeoutError(f"{func.__name__} timed out after {timeout_seconds} seconds.") from exc
    finally:
        if p.is_alive():
            p.join()
    if isinstance(payload, tuple) and len(payload) == 3 and payload[0] is False:
        _, error, tb = payload
        # re-raise with original traceback for visibility
        print("Error in subprocess:", tb, file=sys.stderr)
        raise error
    return payload


def _generate_design_image_worker(
    queue: Queue,
    prompt: str,
    design_type: str,
    output_path: str,
    model_dir: Optional[str] = None,
    demo: bool = True,
    target_width: int = 1600,
    target_height: int = 900,
    allow_local_fallback: Optional[bool] = None,
) -> None:
    """Worker function to generate a base design image.

    This function is intended to run in its own process.  It writes
    the generated image to ``output_path`` and returns ``output_path``
    back through the queue on success.

    Args:
        queue: Multiprocessing queue for results.
        prompt: Text prompt describing the desired design.
        design_type: "interior" or "exterior".
        output_path: Absolute path where the generated image will be saved.
        model_dir: Optional directory containing a pretrained diffusion model.
        demo: If True, a placeholder image is generated instead of
            performing inference.
    """
    local_fallback_allowed = _resolve_local_fallback_allowed(allow_local_fallback)
    remote_errors: List[str] = []
    if config.USE_REMOTE_IMAGE:
        try:
            queue.put(_generate_with_huggingface(prompt, output_path, target_width=target_width, target_height=target_height))
            return
        except Exception as exc:
            remote_errors.append(f"huggingface: {_describe_remote_error(exc)}")
    if config.USE_GEMINI_IMAGE:
        try:
            queue.put(_generate_with_gemini(prompt, output_path))
            return
        except Exception as exc:
            remote_errors.append(f"gemini: {_describe_remote_error(exc)}")
    if remote_errors and (not local_fallback_allowed or (not demo and model_dir is None)):
        raise RuntimeError("; ".join(remote_errors))
    torch_module, diffusers_module, _ = _load_image_dependencies()
    if demo or diffusers_module is None or torch_module is None or model_dir is None:
        if not demo:
            raise RuntimeError("A generative design model is required for production image generation.")
        # Demo fallback only.
        width, height = target_width, target_height
        img = Image.new("RGB", (width, height), color=(200, 200, 200))
        draw = ImageDraw.Draw(img)
        text = f"Demo {design_type} design\n{prompt}"
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 24)
        except Exception:
            font = ImageFont.load_default()
        text_bbox = draw.multiline_textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        draw.multiline_text(
            ((width - text_w) / 2, (height - text_h) / 2),
            text,
            fill=(50, 50, 50),
            font=font,
            align="center",
        )
        _ensure_aspect_ratio(img, target_width=target_width, target_height=target_height).save(output_path)
        _mark_image_provider(output_path, "demo")
        queue.put(output_path)
        return
    # Real generation using diffusers
    # Attempt to load a stable diffusion pipeline from model_dir.  If the
    # model_dir points to an inpainting model the generation may fail.
    device = "cuda" if torch_module.cuda.is_available() else "cpu"
    try:
        # Some stable diffusion checkpoints are packaged with
        # ``DiffusionPipeline``.  Use this generic loader to support a
        # variety of model variants.
        from diffusers import DiffusionPipeline  # type: ignore
        model_kwargs: Dict[str, Any] = {"safety_checker": None}
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch_module.float16
        pipe = DiffusionPipeline.from_pretrained(model_dir, **model_kwargs)
        pipe.to(device)
        pipe.enable_attention_slicing()
        # Generate image
        image = _ensure_aspect_ratio(
            pipe(prompt=prompt, num_inference_steps=50).images[0],
            target_width=target_width,
            target_height=target_height,
        )
        image.save(output_path)
        _mark_image_provider(output_path, "local")
        # Clean up to free memory
        del pipe
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()
        queue.put(output_path)
    except Exception as e:
        if demo:
            placeholder = Image.new("RGB", (target_width, target_height), color=(220, 220, 220))
            draw = ImageDraw.Draw(placeholder)
            msg = f"Failed to generate image via model\n{str(e)}"
            draw.multiline_text((10, 10), msg, fill=(0, 0, 0))
            _ensure_aspect_ratio(placeholder, target_width=target_width, target_height=target_height).save(output_path)
            _mark_image_provider(output_path, "demo")
            queue.put(output_path)
            return
        raise


def _inpaint_image_worker(
    queue: Queue,
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
    model_dir: Optional[str] = None,
    demo: bool = True,
    edit_mode: Optional[str] = None,
    denoise_strength: Optional[float] = None,
    allow_local_fallback: Optional[bool] = None,
) -> None:
    """Worker function to inpaint a masked region of an image.

    This function is intended to run in its own process.  It reads
    ``image_path`` and ``mask_path``, performs inpainting guided by
    ``prompt`` and writes the result to ``output_path``.
    On success it puts ``output_path`` into the queue.

    Args:
        queue: Multiprocessing queue for results.
        image_path: Path to the input image.
        mask_path: Path to a binary mask image (white = region to edit).
        prompt: Textual description of the desired modification.
        output_path: Where to save the edited image.
        model_dir: Optional directory containing the inpainting model.
        demo: If True, a lightweight OpenCV inpainting is applied instead
            of a diffusion model.
    """
    # Load images
    original = Image.open(image_path).convert("RGB")
    mask_img = _load_mask_for_image(mask_path, original.size)
    normalized_mode = _normalize_edit_mode(prompt, edit_mode)
    recipe = _get_edit_recipe(normalized_mode, denoise_strength)
    remote_error: Optional[Exception] = None
    local_fallback_allowed = _resolve_local_fallback_allowed(allow_local_fallback)
    if normalized_mode == EDIT_MODE_REMOVE:
        try:
            queue.put(_remove_with_iopaint(image_path, mask_path, output_path))
            return
        except Exception:
            queue.put(_remove_with_fallback(image_path, mask_path, output_path))
            return
    if normalized_mode == EDIT_MODE_RECOLOR:
        try:
            queue.put(_recolor_masked_region(image_path, mask_path, prompt, output_path, recipe["denoise_strength"]))
            return
        except Exception:
            pass
    if config.USE_REMOTE_INPAINT:
        try:
            queue.put(
                _inpaint_with_huggingface(
                    image_path=image_path,
                    mask_path=mask_path,
                    prompt=prompt,
                    output_path=output_path,
                    edit_mode=normalized_mode,
                    denoise_strength=recipe["denoise_strength"],
                )
            )
            return
        except Exception as exc:
            remote_error = exc
            if not local_fallback_allowed:
                raise
    torch_module, diffusers_module, _ = _load_image_dependencies()
    local_model_source = _resolve_local_inpaint_model_source(model_dir)
    if demo or diffusers_module is None or torch_module is None or local_model_source is None:
        action_label = "wall or surface recolor" if normalized_mode == EDIT_MODE_RECOLOR else "add or replace"
        detail_parts: List[str] = []
        if remote_error is not None:
            detail_parts.append(f"remote provider failed: {remote_error}")
        if IMAGE_IMPORT_ERROR:
            detail_parts.append(f"local pipeline import failed: {IMAGE_IMPORT_ERROR}")
        if local_model_source is None:
            detail_parts.append("no local inpainting model source is configured")
        details = f" Details: {'; '.join(detail_parts)}." if detail_parts else ""
        raise RuntimeError(f"A generative inpainting model is required for {action_label} edits.{details}")
    crop_mask = _expand_mask(mask_img, radius=int(recipe["expand_radius"]))
    crop_box = _get_mask_bounding_box(
        crop_mask,
        padding_ratio=float(recipe["padding_ratio"]),
        min_padding=int(recipe["min_padding"]),
    )
    if crop_box is None:
        original.save(output_path)
        queue.put(output_path)
        return
    device = "cuda" if torch_module.cuda.is_available() else "cpu"
    try:
        from diffusers import StableDiffusionInpaintPipeline  # type: ignore
        model_kwargs: Dict[str, Any] = {"safety_checker": None}
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch_module.float16
        hf_api_key = next(iter(_iter_huggingface_api_keys()), None)
        if hf_api_key and not os.path.isdir(local_model_source):
            model_kwargs["token"] = hf_api_key
        try:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(local_model_source, **model_kwargs)
        except TypeError:
            if hf_api_key and not os.path.isdir(local_model_source):
                retry_kwargs = {key: value for key, value in model_kwargs.items() if key != "token"}
                retry_kwargs["use_auth_token"] = hf_api_key
                pipe = StableDiffusionInpaintPipeline.from_pretrained(local_model_source, **retry_kwargs)
            else:
                raise
        pipe.to(device)
        pipe.enable_attention_slicing()
        edit_prompt, _ = _build_edit_prompts(prompt, normalized_mode)
        image_crop = original.crop(crop_box).convert("RGB")
        mask_crop = crop_mask.crop(crop_box).convert("L")
        generate_kwargs: Dict[str, Any] = {
            "prompt": edit_prompt,
            "image": image_crop,
            "mask_image": mask_crop,
            "num_inference_steps": int(recipe["num_inference_steps"]),
            "guidance_scale": float(recipe["guidance_scale"]),
        }
        if recipe["denoise_strength"] is not None:
            try:
                result_crop = pipe(strength=float(recipe["denoise_strength"]), **generate_kwargs).images[0]
            except Exception:
                result_crop = pipe(**generate_kwargs).images[0]
        else:
            result_crop = pipe(**generate_kwargs).images[0]
        result = _compose_masked_edit(
            original,
            result_crop,
            mask_crop,
            crop_box,
            blur_radius=int(recipe["blend_radius"]),
        )
        result.save(output_path)
        _mark_image_provider(output_path, "local")
        # Clean up
        del pipe
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()
        queue.put(output_path)
    except Exception as exc:
        detail_parts = [f"local pipeline failed: {exc}"]
        if remote_error is not None:
            detail_parts.insert(0, f"remote provider failed: {remote_error}")
        raise RuntimeError(f"Generative inpainting failed. Details: {'; '.join(detail_parts)}.") from exc


def generate_design_image(
    prompt: str,
    design_type: str,
    output_path: str,
    model_dir: Optional[str] = None,
    demo: bool = True,
    target_width: int = 1600,
    target_height: int = 900,
    allow_local_fallback: Optional[bool] = None,
    timeout_seconds: Optional[float] = 900.0,
) -> str:
    """Public API for generating a base design image in a subprocess.

    Args:
        prompt: Description of the desired interior or exterior.
        design_type: 'interior' or 'exterior'.
        output_path: Where to save the generated image.
        model_dir: Directory containing the diffusion model (optional).
        demo: Whether to run in demo mode.

    Returns:
        The path to the generated image.
    """
    return run_in_process(
        _generate_design_image_worker,
        prompt,
        design_type,
        output_path,
        model_dir,
        demo,
        target_width,
        target_height,
        allow_local_fallback,
        timeout_seconds=timeout_seconds,
    )


def inpaint_image(
    image_path: str,
    mask_path: str,
    prompt: str,
    output_path: str,
    model_dir: Optional[str] = None,
    demo: bool = True,
    edit_mode: Optional[str] = None,
    denoise_strength: Optional[float] = None,
    allow_local_fallback: Optional[bool] = None,
    timeout_seconds: Optional[float] = 900.0,
) -> str:
    """Public API for inpainting a masked region of an image in a subprocess.

    Args:
        image_path: Path to the input image.
        mask_path: Path to a binary mask image where white pixels denote
            areas to modify.
        prompt: Description of the desired change.
        output_path: Where to save the edited image.
        model_dir: Directory containing the inpainting model (optional).
        demo: Whether to run in demo mode.
        edit_mode: One of remove, replace, or recolor.
        denoise_strength: Optional edit strength for replace and recolor flows.

    Returns:
        The path to the edited image.
    """
    return run_in_process(
        _inpaint_image_worker,
        image_path,
        mask_path,
        prompt,
        output_path,
        model_dir,
        demo,
        edit_mode,
        denoise_strength,
        allow_local_fallback,
        timeout_seconds=timeout_seconds,
    )
