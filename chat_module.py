"""Chatbot module for the design application.

This module wraps a conversational AI model in a multiprocessing friendly
API.  The chatbot remains completely separate from the image generation
pipeline so that both models are never loaded in memory at the same time.
The module uses Gemini chat models first in production mode. OpenRouter free
models remain a lower priority fallback when Gemini is unavailable.

Usage:
    response = get_chat_response("Change wall color to blue", history=[], model_dir="models/tinyllama")

The ``history`` parameter is a list of previous turns in the conversation
represented as dictionaries with ``"role"`` and ``"content"`` keys.
"""

from __future__ import annotations

import os
import random
import sys
import time
import traceback
from importlib.util import find_spec
from multiprocessing import Process, Queue
from typing import Any, Callable, Dict, List, Optional, Tuple

import config

torch = None  # type: ignore
AutoModelForCausalLM = None  # type: ignore
AutoTokenizer = None  # type: ignore
CHAT_IMPORT_ERROR: Optional[str] = None
GEMINI_CLIENT_IMPORT_ERROR: Optional[str] = None


def _load_chat_dependencies() -> Tuple[Any, Any, Any, Optional[str]]:
    global torch, AutoModelForCausalLM, AutoTokenizer, CHAT_IMPORT_ERROR
    if torch is not None and AutoModelForCausalLM is not None and AutoTokenizer is not None:
        return torch, AutoModelForCausalLM, AutoTokenizer, CHAT_IMPORT_ERROR
    try:
        import torch as _torch  # type: ignore
        from transformers import AutoModelForCausalLM as _AutoModelForCausalLM, AutoTokenizer as _AutoTokenizer  # type: ignore
    except Exception as exc:
        CHAT_IMPORT_ERROR = str(exc)
        return None, None, None, CHAT_IMPORT_ERROR
    torch = _torch
    AutoModelForCausalLM = _AutoModelForCausalLM
    AutoTokenizer = _AutoTokenizer
    CHAT_IMPORT_ERROR = None
    return torch, AutoModelForCausalLM, AutoTokenizer, CHAT_IMPORT_ERROR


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


DESIGN_DOMAIN_KEYWORDS = {
    "architect",
    "architecture",
    "interior",
    "exterior",
    "design",
    "room",
    "space",
    "layout",
    "floor",
    "plan",
    "lighting",
    "light",
    "wall",
    "ceiling",
    "window",
    "door",
    "facade",
    "elevation",
    "furniture",
    "decor",
    "material",
    "texture",
    "palette",
    "color",
    "colour",
    "kitchen",
    "bedroom",
    "bathroom",
    "living",
    "sofa",
    "chair",
    "table",
    "cabinet",
    "landscape",
    "garden",
    "villa",
    "house",
    "office",
    "workspace",
    "renovation",
    "remodel",
    "inpaint",
    "prompt",
    "render",
    "3d",
}

DESIGN_FOLLOW_UP_HINTS = {
    "it",
    "this",
    "that",
    "same",
    "idea",
    "ideas",
    "suggest",
    "suggestion",
    "recommend",
    "recommendation",
    "style",
    "styles",
    "vibe",
    "look",
    "feel",
    "option",
    "options",
    "change",
    "changes",
    "make",
    "improve",
    "warmer",
    "cooler",
    "brighter",
    "darker",
    "larger",
    "smaller",
    "change",
    "adjust",
    "update",
    "revise",
    "improve",
    "refine",
}

NON_DESIGN_TOPICS = {
    "music",
    "movie",
    "sports",
    "football",
    "cricket",
    "politics",
    "stock",
    "crypto",
    "python",
    "code",
    "programming",
    "math",
    "weather",
    "news",
    "gaming",
    "game",
    "history",
    "joke",
    "travel",
}

OUT_OF_SCOPE_REPLY = (
    "I only handle architecture, interior, exterior, space-planning, and design-edit questions. "
    "Ask me about layouts, materials, colors, lighting, furniture, facades, landscaping, or AI design prompts."
)


def _build_system_prompt(project_context: Optional[str]) -> str:
    prompt = (
        "You are AI Designer Assistant. You only answer questions about architecture, interior design, exterior design, "
        "space planning, materials, lighting, furniture, facades, landscaping, renovation ideas, and AI image editing or prompt-writing for design.\n"
        "Rules:\n"
        "- Stay within architecture, interior, exterior, and design workflow topics.\n"
        "- If the user asks about unrelated topics, politely refuse and redirect them to design topics.\n"
        "- Keep answers practical, spatially aware, and concise.\n"
        "- When the user asks for edits, preserve geometry, realism, and the original scene structure.\n"
        "- Understand follow-up references such as 'this room', 'make it warmer', or 'change the facade' from chat history.\n"
    )
    if project_context:
        prompt += "\nSelected project context:\n" + project_context + "\n"
    return prompt


def _is_design_domain_prompt(prompt: str, history: List[Dict[str, str]], project_context: Optional[str]) -> bool:
    lowered = prompt.lower()
    if any(topic in lowered for topic in NON_DESIGN_TOPICS):
        return False
    if any(keyword in lowered for keyword in DESIGN_DOMAIN_KEYWORDS):
        return True
    tokens = set(lowered.replace(",", " ").replace(".", " ").split())
    if (project_context or history) and any(hint in tokens for hint in DESIGN_FOLLOW_UP_HINTS):
        return True
    if (project_context or history) and len(tokens) <= 6:
        return True
    return False


def _build_demo_reply(prompt: str, project_context: Optional[str]) -> str:
    user_text = prompt.lower()
    context_prefix = ""
    if project_context:
        first_line = project_context.splitlines()[0].strip()
        if first_line:
            context_prefix = f"Based on {first_line.lower()}, "
    if any(word in user_text for word in ["color", "colour", "wall", "palette"]):
        return (
            f"{context_prefix}I would use a controlled palette with one dominant neutral, one accent tone, and warm supporting textures. "
            "If you want, I can suggest exact wall, trim, and furniture color combinations."
        )
    if any(word in user_text for word in ["furniture", "sofa", "chair", "table", "layout"]):
        return (
            f"{context_prefix}focus on circulation first: keep the main walking path open, anchor the room with the largest piece, "
            "and then balance secondary furniture by scale and viewing direction."
        )
    if any(word in user_text for word in ["lighting", "light", "lamp", "warm", "bright"]):
        return (
            f"{context_prefix}I would layer ambient, task, and accent lighting. Use warm indirect light for comfort, "
            "then add focused lighting only where activity or visual emphasis is needed."
        )
    if any(word in user_text for word in ["exterior", "facade", "elevation", "front", "garden", "landscape"]):
        return (
            f"{context_prefix}for exterior design, keep the facade language consistent across materials, openings, and lighting. "
            "A strong base material, controlled accent texture, and landscape framing usually creates the cleanest result."
        )
    if any(word in user_text for word in ["interior", "style", "decor", "material", "texture", "ceiling"]):
        return (
            f"{context_prefix}start by defining the style direction, then align materials, lighting temperature, and furniture silhouettes "
            "so the space reads as one coherent design instead of separate objects."
        )
    return (
        f"{context_prefix}I can help with architecture, interior, exterior, materials, lighting, layouts, facades, landscaping, "
        "or AI prompt ideas for generation and inpainting."
    )


def _build_model_input(
    tokenizer: Any,
    history: List[Dict[str, str]],
    prompt: str,
    project_context: Optional[str],
) -> str:
    messages: List[Dict[str, str]] = [{"role": "system", "content": _build_system_prompt(project_context)}]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": prompt})
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    rendered = [_build_system_prompt(project_context)]
    for message in history[-10:]:
        prefix = "User" if message["role"] == "user" else "Assistant"
        rendered.append(f"{prefix}: {message['content']}")
    rendered.append(f"User: {prompt}")
    rendered.append("Assistant:")
    return "\n".join(rendered)


def _build_chat_messages(history: List[Dict[str, str]], prompt: str, project_context: Optional[str]) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": _build_system_prompt(project_context)}]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": prompt})
    return messages


def _build_gemini_prompt(history: List[Dict[str, str]], prompt: str, project_context: Optional[str]) -> str:
    rendered = ["Conversation:"]
    for message in history[-10:]:
        role = "User" if message.get("role") == "user" else "Assistant"
        rendered.append(f"{role}: {message.get('content', '')}")
    rendered.append(f"User: {prompt}")
    rendered.append("Assistant:")
    return "\n".join(rendered)


def _iter_gemini_chat_models() -> Tuple[str, ...]:
    models = getattr(config, "GEMINI_CHAT_MODELS", ())
    if models:
        return tuple(model for model in models if model)
    fallback = getattr(config, "GEMINI_CHAT_MODEL", None)
    if fallback:
        return (fallback,)
    return ()


def _iter_openrouter_chat_models() -> Tuple[str, ...]:
    models = getattr(config, "OPENROUTER_CHAT_MODELS", ())
    if models:
        return tuple(model for model in models if model)
    fallback = getattr(config, "OPENROUTER_CHAT_MODEL", None)
    if fallback and ("free" in fallback.lower()):
        return (fallback,)
    return ()


def _normalize_message_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part).strip()
    return str(value or "").strip()


def _call_openrouter_chat(
    model_name: str,
    prompt: str,
    history: List[Dict[str, str]],
    project_context: Optional[str],
    *,
    max_tokens: int = 300,
    temperature: float = 0.55,
) -> Tuple[str, str]:
    import requests

    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("OpenRouter is not configured.")
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1",
            "X-Title": "AI Designer",
        },
        json={
            "model": model_name,
            "messages": _build_chat_messages(history, prompt, project_context),
            "temperature": temperature,
            "top_p": 0.92,
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    if not response.ok:
        detail = response.text.strip()
        if not detail:
            detail = response.reason
        raise RuntimeError(f"{response.status_code} {response.reason}: {detail}")
    payload = response.json()
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("OpenRouter returned no choices.")
    message = choices[0].get("message", {})
    content = _normalize_message_content(message.get("content"))
    cleaned = _clean_generated_reply(content)
    if not cleaned or _looks_like_non_answer(cleaned):
        raise RuntimeError("OpenRouter returned an empty reply.")
    active_model = str(payload.get("model") or model_name)
    return cleaned, active_model


def _extract_gemini_text(response: Any) -> str:
    try:
        text = getattr(response, "text", None)
    except Exception:
        text = None
    if isinstance(text, str) and text.strip():
        return text.strip()
    parts: List[Any] = []
    response_parts = getattr(response, "parts", None)
    if response_parts:
        parts.extend(response_parts)
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        candidate_parts = getattr(content, "parts", None)
        if candidate_parts:
            parts.extend(candidate_parts)
    text_parts: List[str] = []
    for part in parts:
        part_text = getattr(part, "text", None)
        if isinstance(part_text, str) and part_text.strip():
            text_parts.append(part_text.strip())
    return "\n".join(text_parts).strip()


def _call_gemini_chat(
    model_name: str,
    api_key: str,
    prompt: str,
    history: List[Dict[str, str]],
    project_context: Optional[str],
    *,
    max_tokens: int = 300,
    temperature: float = 0.55,
) -> Tuple[str, str]:
    genai, types, error = _load_gemini_client()
    if genai is None:
        raise RuntimeError(error or "Gemini chat client is unavailable.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=[_build_gemini_prompt(history, prompt, project_context)],
        config=types.GenerateContentConfig(
            system_instruction=_build_system_prompt(project_context),
            temperature=temperature,
            top_p=0.92,
            max_output_tokens=max_tokens,
        ),
    )
    cleaned = _clean_generated_reply(_extract_gemini_text(response))
    if not cleaned or _looks_like_non_answer(cleaned):
        raise RuntimeError("Gemini returned an empty reply.")
    return cleaned, model_name


def _ordered_gemini_models(preferred_model: Optional[str] = None) -> Tuple[str, ...]:
    models = list(_iter_gemini_chat_models())
    if preferred_model and preferred_model in models:
        models = [preferred_model, *[model for model in models if model != preferred_model]]
    return tuple(models)


def _ordered_openrouter_models(preferred_model: Optional[str] = None) -> Tuple[str, ...]:
    models = list(_iter_openrouter_chat_models())
    if preferred_model and preferred_model in models:
        models = [preferred_model, *[model for model in models if model != preferred_model]]
    return tuple(models)


def warmup_remote_chat_models(preferred_model: Optional[str] = None) -> str:
    last_error: Optional[Exception] = None
    warmup_prompt = "Suggest one practical lighting idea for a modern living room."
    if getattr(config, "USE_GEMINI_CHAT", False):
        for model_name in _ordered_gemini_models(preferred_model):
            for api_key in getattr(config, "GEMINI_API_KEYS", ()):
                try:
                    _, active_model = _call_gemini_chat(
                        model_name,
                        api_key,
                        warmup_prompt,
                        history=[],
                        project_context=None,
                        max_tokens=24,
                        temperature=0.2,
                    )
                    return active_model
                except Exception as exc:
                    last_error = exc
                    continue
    if getattr(config, "USE_OPENROUTER_CHAT", False):
        for model_name in _ordered_openrouter_models(preferred_model):
            try:
                _, active_model = _call_openrouter_chat(
                    model_name,
                    warmup_prompt,
                    history=[],
                    project_context=None,
                    max_tokens=24,
                    temperature=0.2,
                )
                return active_model
            except Exception as exc:
                last_error = exc
                continue
    raise RuntimeError(f"Remote chat is unavailable right now. Try again in a moment. Last error: {last_error}")


def warmup_openrouter_chat_models(preferred_model: Optional[str] = None) -> str:
    return warmup_remote_chat_models(preferred_model)


def _is_retryable_openrouter_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        needle in message
        for needle in (
            "429",
            "too many requests",
            "rate limit",
            "temporarily unavailable",
            "timeout",
            "timed out",
            "connection aborted",
            "service unavailable",
            "gateway timeout",
        )
    )


def _is_retryable_remote_chat_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return _is_retryable_openrouter_error(exc) or any(
        needle in message
        for needle in (
            "503",
            "500",
            "resource exhausted",
            "quota",
            "overloaded",
            "unavailable",
            "deadline exceeded",
        )
    )


def _clean_generated_reply(reply: str) -> str:
    cleaned = reply.strip()
    for marker in ("User:", "Assistant:", "<|user|>", "<|assistant|>", "</s>"):
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0].strip()
    return cleaned


def _looks_like_non_answer(reply: str) -> bool:
    lowered = reply.strip().lower()
    if not lowered:
        return True
    if lowered in {"safe", "user safety: safe", "assistant safety: safe"}:
        return True
    if lowered.startswith("user safety:") or lowered.startswith("assistant safety:"):
        return True
    return False


def _run_worker(queue: Queue, func: Callable, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    try:
        func(queue, *args, **kwargs)
    except Exception as e:
        tb = traceback.format_exc()
        queue.put((False, e, tb))


def run_in_process(func: Callable, *args: Any, **kwargs: Any) -> Any:
    """Execute a function in its own process and return its result.

    This helper mirrors ``image_module.run_in_process`` but is defined
    locally so that chat_module remains self contained.  The target
    function must accept a ``Queue`` as its first argument and put
    either a tuple of (True, result) or (False, exception, traceback)
    into the queue.
    """
    q: Queue = Queue()

    p = Process(target=_run_worker, args=(q, func, args, kwargs))
    p.start()
    payload = q.get()
    p.join()
    if isinstance(payload, tuple) and len(payload) == 3 and payload[0] is False:
        _, error, tb = payload
        print("Error in chat subprocess:", tb, file=sys.stderr)
        raise error
    return payload


def _chat_response_worker(
    queue: Queue,
    prompt: str,
    history: List[Dict[str, str]],
    model_dir: Optional[str] = None,
    demo: bool = True,
    project_context: Optional[str] = None,
    preferred_model: Optional[str] = None,
) -> None:
    """Generate a chat response in a separate process.

    Args:
        queue: Queue used to return the assistant's reply.
        prompt: The latest user message.
        history: List of previous messages with roles "user" or "assistant".
        model_dir: Directory where the TinyLLaMA model is stored.
        demo: When True or if dependencies are missing, use a simple rule-based
            fallback instead of loading a large model.
    """
    if not _is_design_domain_prompt(prompt, history, project_context):
        queue.put(OUT_OF_SCOPE_REPLY)
        return
    if config.USE_REMOTE_CHAT:
        last_error: Optional[Exception] = None
        if getattr(config, "USE_GEMINI_CHAT", False):
            for model_name in _ordered_gemini_models(preferred_model):
                for api_key in getattr(config, "GEMINI_API_KEYS", ()):
                    model_error: Optional[Exception] = None
                    for attempt in range(3):
                        try:
                            reply, active_model = _call_gemini_chat(model_name, api_key, prompt, history, project_context)
                            queue.put({"reply": reply, "model": active_model})
                            return
                        except Exception as exc:
                            model_error = exc
                            if attempt < 2 and _is_retryable_remote_chat_error(exc):
                                time.sleep(1.25 * (attempt + 1))
                                continue
                            break
                    if model_error is not None:
                        last_error = model_error
        if getattr(config, "USE_OPENROUTER_CHAT", False):
            for model_name in _ordered_openrouter_models(preferred_model):
                model_error = None
                for attempt in range(3):
                    try:
                        reply, active_model = _call_openrouter_chat(model_name, prompt, history, project_context)
                        queue.put({"reply": reply, "model": active_model})
                        return
                    except Exception as exc:
                        model_error = exc
                        if attempt < 2 and _is_retryable_remote_chat_error(exc):
                            time.sleep(1.25 * (attempt + 1))
                            continue
                        break
                if model_error is not None:
                    last_error = model_error
        if last_error is not None and _is_retryable_remote_chat_error(last_error):
            raise RuntimeError("Remote chat models are busy right now. Try again in a moment.") from last_error
        raise RuntimeError("Remote chat is unavailable right now. Try again in a moment.") from last_error
    raise RuntimeError("Remote chat is not configured.")


def get_chat_response(
    prompt: str,
    history: List[Dict[str, str]],
    model_dir: Optional[str] = None,
    demo: bool = True,
    project_context: Optional[str] = None,
    preferred_model: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Public API to obtain a chat response in a subprocess.

    Args:
        prompt: The latest user message.
        history: Previous conversation turns, each with ``role`` and ``content``.
        model_dir: Directory where the TinyLLaMA weights are stored.
        demo: Whether to run in demo mode (simple fallback).

    Returns:
    Assistant response payload with reply text and active model.
    """
    payload = run_in_process(
        _chat_response_worker,
        prompt,
        history,
        model_dir,
        demo,
        project_context,
        preferred_model,
    )
    if isinstance(payload, dict):
        return payload
    return {"reply": str(payload), "model": None}
