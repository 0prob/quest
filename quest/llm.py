"""Pluggable LLM client with provider auto-detection and retry/backoff.

Supported providers (selected via QUEST_PROVIDER or auto-detected from API keys):
  - anthropic (ANTHROPIC_API_KEY)
  - openai    (OPENAI_API_KEY, optional OPENAI_BASE_URL for compatible APIs)
  - gemini    (GEMINI_API_KEY)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

MODEL = os.environ.get("QUEST_MODEL", "")
CONFIG_PATH = os.path.expanduser("~/.config/quest/config.json")


def load_config(path: str | None = None) -> dict:
    p = path or CONFIG_PATH
    if not os.path.exists(p):
        return {}
    try:
        with open(p) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(cfg: dict, path: str | None = None) -> str:
    p = path or CONFIG_PATH
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(cfg, f, indent=2)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return p


def _cfg_get(env_key: str, cfg_key: str, default: str = "") -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    return str(load_config().get(cfg_key, "") or "").strip() or default


class LLMUnavailable(RuntimeError):
    pass


class LLMProvider(Protocol):
    def available(self) -> bool: ...
    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str: ...


def _post_json(url: str, headers: dict[str, str], body: dict, retries: int = 2) -> dict:
    payload = json.dumps(body).encode()
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
                last_err = LLMUnavailable(f"API error {e.code}: {msg}")
                continue
            raise LLMUnavailable(f"API error {e.code}: {msg}") from e
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
                last_err = LLMUnavailable(f"Request failed: {e}")
                continue
            raise LLMUnavailable(f"Request failed: {e}") from e
    raise last_err or LLMUnavailable("Request failed")


class AnthropicProvider:
    default_model = "claude-sonnet-5"

    def available(self) -> bool:
        return bool(_cfg_get("ANTHROPIC_API_KEY", "anthropic_api_key"))

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        api_key = _cfg_get("ANTHROPIC_API_KEY", "anthropic_api_key")
        if not api_key:
            raise LLMUnavailable("ANTHROPIC_API_KEY not set")
        model = _cfg_get("QUEST_MODEL", "model") or MODEL or self.default_model
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            headers={
                "content-type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            body={
                "model": model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        parts = data.get("content", [])
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text")


class OpenAIProvider:
    default_model = "gpt-4o"

    def available(self) -> bool:
        return bool(_cfg_get("OPENAI_API_KEY", "openai_api_key"))

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        api_key = _cfg_get("OPENAI_API_KEY", "openai_api_key")
        if not api_key:
            raise LLMUnavailable("OPENAI_API_KEY not set")
        base_url = (_cfg_get("OPENAI_BASE_URL", "openai_base_url", "https://api.openai.com/v1")).rstrip("/")
        model = _cfg_get("QUEST_MODEL", "model") or MODEL or self.default_model
        data = _post_json(
            f"{base_url}/chat/completions",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {api_key}",
            },
            body={
                "model": model,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        choices = data.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "") or ""


class GeminiProvider:
    default_model = "gemini-2.5-flash"

    def available(self) -> bool:
        return bool(_cfg_get("GEMINI_API_KEY", "gemini_api_key"))

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        api_key = _cfg_get("GEMINI_API_KEY", "gemini_api_key")
        if not api_key:
            raise LLMUnavailable("GEMINI_API_KEY not set")
        model = _cfg_get("QUEST_MODEL", "model") or MODEL or self.default_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        data = _post_json(
            url,
            headers={"content-type": "application/json"},
            body={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": max_tokens},
            },
        )
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)


_PROVIDERS = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
}

_custom_provider: LLMProvider | None = None


def set_provider(provider: LLMProvider | None) -> None:
    """Register a custom provider instance (or None to restore env auto-detection)."""
    global _custom_provider
    _custom_provider = provider


def get_provider() -> LLMProvider:
    if _custom_provider is not None:
        return _custom_provider
    explicit = _cfg_get("QUEST_PROVIDER", "provider").lower()
    if explicit and explicit != "auto":
        cls = _PROVIDERS.get(explicit)
        if not cls:
            raise LLMUnavailable(f"Unknown QUEST_PROVIDER: {explicit}")
        return cls()
    for name in ("anthropic", "openai", "gemini"):
        inst = _PROVIDERS[name]()
        if inst.available():
            return inst
    return AnthropicProvider()


def available() -> bool:
    try:
        return get_provider().available()
    except LLMUnavailable:
        return False


def complete(system: str, user: str, max_tokens: int = 1200) -> str:
    return get_provider().complete(system, user, max_tokens=max_tokens)


def complete_json(system: str, user: str, max_tokens: int = 1500) -> dict | list:
    text = complete(system + "\n\nRespond with ONLY valid JSON, no prose, no markdown fences.", user, max_tokens)
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError as e:
                raise LLMUnavailable(f"Invalid JSON from LLM: {e}") from e
        raise LLMUnavailable("Invalid JSON from LLM")
