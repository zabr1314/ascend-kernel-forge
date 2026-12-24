"""Air-Gapped Domestic Open-Source LLM Clients for AscendKernelForge.

Supports zero-dependency OpenAI-compatible HTTP calls directly to self-hosted
domestic open-source models (DeepSeek-R1/V3, Qwen3-Coder, Qwen2.5-Coder) served
via Ollama, vLLM, or SGLang on localhost or private intranet endpoints.
Includes an optional strict air-gap firewall (`airgap_strict=True`) that
refuses any public/overseas cloud API endpoint before sending a byte.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol, Sequence


DOMESTIC_LLM_PRESETS: dict[str, dict[str, str]] = {
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen3-coder:30b",
        "notes": "Local air-gapped Ollama (supports Qwen3-Coder, DeepSeek-R1, Qwen2.5-Coder; no API key required).",
    },
    "vllm": {
        "base_url": "http://127.0.0.1:8000/v1",
        "default_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "notes": "Self-hosted vLLM OpenAI-compatible server on localhost or intranet.",
    },
    "sglang": {
        "base_url": "http://127.0.0.1:30000/v1",
        "default_model": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "notes": "Self-hosted SGLang OpenAI-compatible server on localhost or intranet.",
    },
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_PRIVATE_SUFFIXES = (".local", ".internal", ".lan", ".corp", ".intranet")


class LLMClient(Protocol):
    model: str
    base_url: str
    is_simulated: bool
    airgap_verified: bool

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


def is_airgap_safe_url(base_url: str, allowed_hosts: Sequence[str] = ()) -> tuple[bool, str]:
    """Check whether `base_url` points exclusively to loopback, RFC1918 private intranet, or allowlisted hosts."""
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported URL scheme '{parsed.scheme}' (expected http/https)."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in base_url."

    allow = {h.strip().lower() for h in allowed_hosts if h.strip()}
    if host in allow:
        return True, f"Host '{host}' explicitly allowlisted for intranet deployment."

    if host == "localhost" or host.endswith(_PRIVATE_SUFFIXES):
        return True, f"Local/private hostname '{host}' permitted under strict air-gap policy."

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return (
            False,
            f"Blocked non-private external host '{host}' under airgap_strict=True. "
            "Use a self-hosted Ollama/vLLM/SGLang intranet endpoint (DeepSeek/Qwen-Coder) "
            "or explicitly pass allowed_hosts / airgap_strict=False.",
        )

    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return True, f"Private/loopback IP '{ip}' permitted under strict air-gap policy."
    return False, f"Blocked public IP '{ip}' under airgap_strict=True."


def strip_thinking_blocks(text: str) -> tuple[str, int]:
    """Remove DeepSeek-R1 / Qwen3 `<think>...</think>` blocks and return (cleaned_text, removed_chars)."""
    removed = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal removed
        removed += len(match.group(0))
        return ""

    cleaned = _THINK_RE.sub(_repl, text).strip()
    return cleaned, removed


def extract_json_object(raw_text: str) -> tuple[dict[str, Any], int]:
    """Robustly parse a JSON object emitted by DeepSeek-R1 / Qwen3 / OpenAI-compatible models."""
    cleaned, think_chars = strip_thinking_blocks(raw_text)

    # 1. Direct JSON
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, think_chars
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json ... ```
    for match in _JSON_FENCE_RE.finditer(cleaned):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed, think_chars
        except json.JSONDecodeError:
            continue

    # 3. Balanced outer brace scan
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(parsed, dict):
                return parsed, think_chars
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not extract valid JSON object from LLM response (len={len(raw_text)}).")


class OpenAICompatibleLLMClient:
    """Zero-dependency OpenAI-compatible client for domestic self-hosted open-source models.

    Works seamlessly with Ollama (`http://127.0.0.1:11434/v1`), vLLM (`:8000/v1`),
    and SGLang (`:30000/v1`) serving DeepSeek-R1/V3 or Qwen3-Coder with zero
    dependency on overseas cloud APIs.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "http://127.0.0.1:11434/v1",
        *,
        airgap_strict: bool = True,
        allowed_hosts: Sequence[str] = (),
        require_api_key: bool = False,
        temperature: float = 0.2,
        timeout_sec: int = 120,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.airgap_strict = airgap_strict
        self.allowed_hosts = tuple(allowed_hosts)
        self.require_api_key = require_api_key
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers or {})
        self.is_simulated = False

        # Resolve API key opportunistically; local Ollama/vLLM/SGLang need no key.
        self.api_key = api_key if api_key is not None else (
            os.environ.get("AKF_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        )

        safe, reason = is_airgap_safe_url(self.base_url, self.allowed_hosts)
        self.airgap_verified = safe
        if self.airgap_strict and not safe:
            raise PermissionError(reason)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        airgap_strict: bool = True,
        allowed_hosts: Sequence[str] = (),
        temperature: float = 0.2,
        timeout_sec: int = 120,
    ) -> "OpenAICompatibleLLMClient":
        key = preset.strip().lower()
        if key not in DOMESTIC_LLM_PRESETS and not base_url:
            raise ValueError(
                f"Unknown preset '{preset}'. Choose from {sorted(DOMESTIC_LLM_PRESETS)} or pass base_url."
            )
        meta = DOMESTIC_LLM_PRESETS.get(key, {})
        resolved_url = base_url or meta["base_url"]
        resolved_model = model or meta.get("default_model", "qwen3-coder:30b")
        return cls(
            model=resolved_model,
            api_key=api_key,
            base_url=resolved_url,
            airgap_strict=airgap_strict,
            allowed_hosts=allowed_hosts,
            temperature=temperature,
            timeout_sec=timeout_sec,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        safe, reason = is_airgap_safe_url(self.base_url, self.allowed_hosts)
        self.airgap_verified = safe
        if self.airgap_strict and not safe:
            raise PermissionError(reason)
        if self.require_api_key and not self.api_key:
            raise RuntimeError("Missing API key (set AKF_LLM_API_KEY or pass api_key=...).")

        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"LLM endpoint HTTP {exc.code} at {url}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"Failed to reach LLM endpoint {url}: {exc}") from exc
        raise RuntimeError(f"LLM request failed after retries: {last_err}")


class OfflineScriptedLLMClient:
    """Explicitly-labeled scripted simulator for offline CI tests and dry-run demos.

    NEVER used silently — always marks `is_simulated=True` in trajectory logs so
    nobody can confuse offline simulation output with a live model call.
    """

    def __init__(self, responses: Sequence[str], label: str = "offline-scripted-demo"):
        if not responses:
            raise ValueError("OfflineScriptedLLMClient requires at least one scripted response.")
        self.responses = list(responses)
        self.model = f"{label} [SIMULATED — NOT LIVE LLM]"
        self.base_url = "offline://scripted"
        self.is_simulated = True
        self.airgap_verified = True
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        idx = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[idx]
