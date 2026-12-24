"""Air-Gapped Domestic Open-Source LLM Clients for AscendKernelForge.

Supports zero-dependency OpenAI-compatible HTTP calls directly to self-hosted
domestic open-source models (DeepSeek-R1/V3, Qwen3-Coder, Qwen2.5-Coder) served
via Ollama, vLLM, or SGLang on localhost or private intranet endpoints.

Security hardening (`airgap_strict=True`):
  - Blocks non-loopback / non-RFC1918 public hosts before sending a byte;
  - Installs a dedicated `ProxyHandler({})` + `_NoRedirectHandler` opener so
    `HTTP_PROXY`/`HTTPS_PROXY` env vars and HTTP 3xx redirects cannot exfiltrate traffic;
  - Never auto-forwards `OPENAI_API_KEY` over plaintext HTTP to local servers
    (only uses explicit `api_key=` or `AKF_LLM_API_KEY`).
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol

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

_THINK_PAIR_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_PRIVATE_SUFFIXES = (".local", ".internal", ".lan", ".corp", ".intranet")


class LLMClient(Protocol):
    model: str
    base_url: str
    is_simulated: bool
    airgap_verified: bool

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks HTTP 3xx redirects under strict air-gap mode to prevent SSRF/exfiltration."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise PermissionError(
            f"Blocked HTTP {code} redirect to '{newurl}' under airgap_strict=True."
        )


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
    """Remove DeepSeek-R1 / Qwen3 `<think>...</think>` AND prompt-injected unclosed `...</think>` prefixes."""
    removed = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal removed
        removed += len(match.group(0))
        return ""

    cleaned = _THINK_PAIR_RE.sub(_repl, text)

    # Handle chat templates that inject opening `<think>` in the prompt so completion only has `</think>`
    close_idx = cleaned.lower().find("</think>")
    if close_idx != -1:
        end = close_idx + len("</think>")
        removed += end
        cleaned = cleaned[end:]

    return cleaned.strip(), removed


def extract_json_object(raw_text: str) -> tuple[dict[str, Any], int]:
    """Robustly parse the final JSON object emitted by DeepSeek-R1 / Qwen3 / OpenAI-compatible models."""
    cleaned, think_chars = strip_thinking_blocks(raw_text)

    # 1. Direct JSON
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, think_chars
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json ... ``` (prefer the last valid fenced JSON block)
    fenced_matches = list(_JSON_FENCE_RE.finditer(cleaned))
    for match in reversed(fenced_matches):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed, think_chars
        except json.JSONDecodeError:
            continue

    # 3. Balanced outer brace scan (prefer dicts that look like a CandidateProposal)
    decoder = json.JSONDecoder()
    dicts: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        if cleaned[idx] != "{":
            idx += 1
            continue
        try:
            parsed, end_offset = decoder.raw_decode(cleaned[idx:])
            if isinstance(parsed, dict):
                dicts.append(parsed)
                idx += max(1, end_offset)
                continue
        except json.JSONDecodeError:
            pass
        idx += 1

    for cand in reversed(dicts):
        if "kernel_code" in cand or "tile_spec" in cand:
            return cand, think_chars
    if dicts:
        return dicts[-1], think_chars

    raise ValueError(f"Could not extract valid JSON object from LLM response (len={len(raw_text)}).")


class OpenAICompatibleLLMClient:
    """Zero-dependency OpenAI-compatible client for domestic self-hosted open-source models."""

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
        max_tokens: int = 4096,
        timeout_sec: int = 300,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.airgap_strict = airgap_strict
        self.allowed_hosts = tuple(allowed_hosts)
        self.require_api_key = require_api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers or {})
        self.is_simulated = False
        self.last_reasoning_chars = 0
        self.last_finish_reason = ""

        # Never auto-leak OPENAI_API_KEY over plaintext HTTP to localhost/intranet!
        if api_key is not None:
            self.api_key = api_key
        else:
            self.api_key = os.environ.get("AKF_LLM_API_KEY", "")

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
        max_tokens: int = 4096,
        timeout_sec: int = 300,
    ) -> OpenAICompatibleLLMClient:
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
            max_tokens=max_tokens,
            timeout_sec=timeout_sec,
        )

    def _build_opener(self) -> urllib.request.OpenerDirector:
        if self.airgap_strict:
            # Disable HTTP_PROXY/HTTPS_PROXY env overrides AND block 3xx redirects!
            return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        return urllib.request.build_opener()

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
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        opener = self._build_opener()
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with opener.open(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                self.last_finish_reason = str(choice.get("finish_reason") or "")
                msg = choice.get("message") or {}
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                self.last_reasoning_chars = len(reasoning) if isinstance(reasoning, str) else 0
                content = msg.get("content")
                if content is None:
                    content = ""
                text = str(content)
                if reasoning and "<think>" not in text:
                    # Preserve reasoning length accounting cleanly in unified parser
                    text = f"<think>{reasoning}</think>\n{text}"
                if self.last_finish_reason == "length" and not text.rstrip().endswith("}"):
                    raise RuntimeError(
                        f"LLM response truncated at max_tokens={self.max_tokens} (finish_reason='length')."
                    )
                return text
            except PermissionError:
                raise
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"LLM endpoint HTTP {exc.code} at {url}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionResetError) as exc:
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
