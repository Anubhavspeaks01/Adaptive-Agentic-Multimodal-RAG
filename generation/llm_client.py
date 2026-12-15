"""Unified Multimodal LLM Client supporting Google Gemini (google-genai) and OpenAI-compatible APIs.

Provides text generation, structured JSON extraction, true image+text multimodal calls,
and deterministic token usage accounting for research benchmarking.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    text: str
    usage: TokenUsage
    model: str
    provider: str


_GEMINI_RATE_LOCK = threading.Lock()
_LAST_GEMINI_CALL_TS = 0.0
_EXHAUSTED_DAILY_MODELS: set[str] = set()
_GEMINI_FALLBACK_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
]


def _pace_gemini_call() -> None:
    """Pace Gemini requests to respect free-tier RPM limits without dropping calls."""
    global _LAST_GEMINI_CALL_TS
    try:
        min_interval = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.1"))
    except ValueError:
        min_interval = 4.1
    if min_interval <= 0:
        return
    with _GEMINI_RATE_LOCK:
        now = time.monotonic()
        wait_s = min_interval - (now - _LAST_GEMINI_CALL_TS)
        if wait_s > 0:
            time.sleep(wait_s)
        _LAST_GEMINI_CALL_TS = time.monotonic()


def _parse_retry_delay(err_str: str, default_sec: float = 15.0) -> float:
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
    if m:
        return min(65.0, max(2.0, float(m.group(1)) + 1.5))
    m2 = re.search(r"'retryDelay':\s*'(\d+)s'", err_str)
    if m2:
        return min(65.0, max(2.0, float(m2.group(1)) + 1.5))
    return default_sec


def _is_daily_quota_or_unavailable(err_str: str) -> bool:
    return (
        "PerDay" in err_str
        or "requests per day" in err_str.lower()
        or "404" in err_str
        or "NOT_FOUND" in err_str
    )


def _is_valid_key(key: Optional[str]) -> bool:
    if not key:
        return False
    stripped = key.strip()
    if not stripped:
        return False
    placeholders = ("sk-proj-placeholder", "your-", "placeholder", "changeme")
    return not any(stripped.lower().startswith(p) for p in placeholders)


def _extract_json_block(text: str) -> Optional[Any]:
    """Extract JSON object or array from raw LLM text output."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try locating outermost { ... } or [ ... ]
    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        s_idx = cleaned.find(start_ch)
        e_idx = cleaned.rfind(end_ch)
        if s_idx != -1 and e_idx > s_idx:
            try:
                return json.loads(cleaned[s_idx : e_idx + 1])
            except json.JSONDecodeError:
                continue
    return None


class MultimodalLLMClient:
    """Unified VLM/LLM wrapper prioritizing Google Gemini (`google-genai`) with OpenAI-compatible fallback."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        settings = get_settings()
        self.provider = (provider or settings.generation.provider or "gemini").lower()
        self.model_name = model_name or settings.generation.model_name or "gemini-3.5-flash-lite"
        self.temperature = temperature if temperature is not None else settings.generation.temperature
        self.max_tokens = max_tokens if max_tokens is not None else settings.generation.max_tokens
        self.api_base = api_base or os.getenv("VLM_API_BASE") or settings.generation.api_base

        if api_key == "":
            self.gemini_api_key = ""
            self.openai_api_key = ""
        else:
            self.gemini_api_key = (
                api_key if (api_key and self.provider == "gemini") else None
            ) or os.getenv("GEMINI_API_KEY") or settings.gemini_api_key

            self.openai_api_key = (
                api_key if (api_key and self.provider != "gemini") else None
            ) or os.getenv("OPENAI_API_KEY") or os.getenv("VLM_API_KEY") or settings.openai_api_key

        self._gemini_client = None
        self._openai_client = None

    @property
    def is_available(self) -> bool:
        """Return True if a live API key is configured for Gemini or OpenAI-compatible backend."""
        if self.provider == "gemini" and _is_valid_key(self.gemini_api_key):
            return True
        if _is_valid_key(self.openai_api_key):
            return True
        if _is_valid_key(self.gemini_api_key):
            return True
        return False

    def _get_gemini_client(self):
        if self._gemini_client is not None:
            return self._gemini_client
        if not _is_valid_key(self.gemini_api_key):
            return None
        try:
            from google import genai
            from google.genai import types
            self._gemini_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=25000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            return self._gemini_client
        except Exception as e:
            logger.warning(f"Failed to initialize google-genai Client: {e}")
            return None

    def _get_openai_client(self):
        if self._openai_client is not None:
            return self._openai_client
        if not _is_valid_key(self.openai_api_key):
            return None
        try:
            from openai import OpenAI
            self._openai_client = OpenAI(base_url=self.api_base, api_key=self.openai_api_key)
            return self._openai_client
        except Exception as e:
            logger.warning(f"Failed to initialize OpenAI client: {e}")
            return None

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
        json_mode: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[LLMResponse]:
        """Generate a text or multimodal response from the configured LLM/VLM."""
        temp = self.temperature if temperature is None else temperature
        max_tok = self.max_tokens if max_tokens is None else max_tokens
        valid_images = [p for p in (image_paths or []) if p and Path(p).is_file()]

        if self.provider == "gemini" and _is_valid_key(self.gemini_api_key):
            res = self._call_gemini(prompt, system_prompt, valid_images, json_mode, temp, max_tok)
            if res is not None:
                return res

        if _is_valid_key(self.openai_api_key):
            res = self._call_openai(prompt, system_prompt, valid_images, json_mode, temp, max_tok)
            if res is not None:
                return res

        # If provider was set to openai_compatible without key, still check Gemini key
        if self.provider != "gemini" and _is_valid_key(self.gemini_api_key):
            return self._call_gemini(prompt, system_prompt, valid_images, json_mode, temp, max_tok)

        return None

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
        temperature: float = 0.0,
    ) -> tuple[Optional[Any], TokenUsage]:
        """Call LLM/VLM expecting a JSON response, returning parsed object and token usage."""
        resp = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            image_paths=image_paths,
            json_mode=True,
            temperature=temperature,
        )
        if resp is None:
            return None, TokenUsage()
        parsed = _extract_json_block(resp.text)
        return parsed, resp.usage

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: Optional[str],
        image_paths: List[str],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> Optional[LLMResponse]:
        client = self._get_gemini_client()
        if client is None:
            return None

        try:
            from google.genai import types

            contents: List[Any] = [prompt]
            for img_path in image_paths[:6]:
                try:
                    img_bytes = Path(img_path).read_bytes()
                    mime_type, _ = mimetypes.guess_type(img_path)
                    contents.append(
                        types.Part.from_bytes(
                            data=img_bytes,
                            mime_type=mime_type or "image/png",
                        )
                    )
                except Exception as img_err:
                    logger.debug(f"Could not attach image '{img_path}' to Gemini call: {img_err}")

            config_kwargs: Dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            if system_prompt:
                config_kwargs["system_instruction"] = system_prompt
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"

            candidate_models = [self.model_name] + [
                m for m in _GEMINI_FALLBACK_ORDER if m != self.model_name
            ]
            candidate_models = [m for m in candidate_models if m not in _EXHAUSTED_DAILY_MODELS]
            if not candidate_models:
                logger.warning("All configured Gemini models have exhausted daily quota.")
                return None

            response = None
            used_model = candidate_models[0]
            for model_id in candidate_models:
                max_retries = 3
                for attempt in range(max_retries):
                    _pace_gemini_call()
                    try:
                        response = client.models.generate_content(
                            model=model_id,
                            contents=contents,
                            config=types.GenerateContentConfig(**config_kwargs),
                        )
                        used_model = model_id
                        break
                    except Exception as api_err:
                        err_msg = str(api_err)
                        if _is_daily_quota_or_unavailable(err_msg):
                            logger.warning(f"Gemini model '{model_id}' daily quota/unavailable; rotating to fallback.")
                            _EXHAUSTED_DAILY_MODELS.add(model_id)
                            break
                        if ("429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "503" in err_msg or "UNAVAILABLE" in err_msg or "504" in err_msg or "DEADLINE_EXCEEDED" in err_msg or "nodename" in err_msg or "timed out" in err_msg.lower()) and attempt < max_retries - 1:
                            delay = _parse_retry_delay(err_msg, default_sec=4.0 if ("nodename" in err_msg or "504" in err_msg) else 8.0)
                            logger.info(f"Gemini transient rate/network limit on '{model_id}'; retrying in {delay:.1f}s...")
                            time.sleep(delay)
                            continue
                        if any(code in err_msg for code in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED")):
                            logger.warning(f"Gemini model '{model_id}' unavailable/timed out; rotating to fallback.")
                            break
                        raise
                if response is not None:
                    break

            if response is None:
                return None

            text = (getattr(response, "text", None) or "").strip()
            usage_meta = getattr(response, "usage_metadata", None)
            p_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
            t_tok = int(getattr(usage_meta, "total_token_count", 0) or (p_tok + c_tok))

            return LLMResponse(
                text=text,
                usage=TokenUsage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok),
                model=used_model,
                provider="gemini",
            )
        except Exception as e:
            logger.warning(f"Gemini API call failed ({self.model_name}): {e}")
            return None

    def _call_openai(
        self,
        prompt: str,
        system_prompt: Optional[str],
        image_paths: List[str],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> Optional[LLMResponse]:
        client = self._get_openai_client()
        if client is None:
            return None

        try:
            user_content: Any
            if image_paths:
                content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
                for img_path in image_paths[:6]:
                    try:
                        raw = Path(img_path).read_bytes()
                        b64 = base64.b64encode(raw).decode("utf-8")
                        mime_type, _ = mimetypes.guess_type(img_path)
                        content_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type or 'image/png'};base64,{b64}"},
                            }
                        )
                    except Exception as img_err:
                        logger.debug(f"Could not encode image '{img_path}': {img_err}")
                user_content = content_parts
            else:
                user_content = prompt

            messages = [
                {"role": "system", "content": system_prompt or "You are a precise multimodal research assistant."},
                {"role": "user", "content": user_content},
            ]
            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            text = (response.choices[0].message.content or "").strip()
            usage_obj = getattr(response, "usage", None)
            p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            t_tok = int(getattr(usage_obj, "total_tokens", 0) or (p_tok + c_tok))

            return LLMResponse(
                text=text,
                usage=TokenUsage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok),
                model=self.model_name,
                provider="openai_compatible",
            )
        except Exception as e:
            logger.warning(f"OpenAI-compatible API call failed ({self.model_name}): {e}")
            return None
