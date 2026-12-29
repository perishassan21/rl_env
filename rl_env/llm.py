"""Connect real models to the environment through any OpenAI-compatible chat API.

The default endpoint is OpenRouter, which serves many vendors' models with one key. The key
is read from an environment variable and never written to disk, results or error messages.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

OPENROUTER_URL = "https://openrouter.ai/api/v1"
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "host.docker.internal")
_RETRYABLE = (408, 409, 429, 500, 502, 503, 504, 520, 522, 524, 529)
_MAX_WAIT_SECONDS = 60.0

SYSTEM_PROMPT = (
    "You are an agent completing a task with tools. Reply with exactly one JSON object per turn, "
    'in the form {"tool": "<name>", "args": {...}}, and nothing else. You will then see the '
    "tool's result and can make your next call. Finish by calling submit."
)


class ApiError(RuntimeError):
    """The API failed for this request. The episode has no valid score."""


class FatalApiError(ApiError):
    """Retrying cannot help (bad key, no credit). Stop the whole run."""


class ModelUnavailable(ApiError):
    """This model cannot be used (unknown name, unsupported request). Try the next one."""


class BudgetExceeded(RuntimeError):
    """The spending cap was reached. Stop the whole run and keep the results so far."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # following a redirect could send the API key to another host


class ChatClient:
    """Minimal chat-completions client with retries, usage accounting and a spending cap."""

    def __init__(
        self,
        api_key: str = "",
        *,
        base_url: str = OPENROUTER_URL,
        max_cost: float | None = 1.0,
        max_tokens: int = 4000,
        temperature: float | None = 0.0,
        timeout: float = 180.0,
        retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ):
        url = urlsplit(base_url)
        if url.scheme != "https" and not (url.scheme == "http" and url.hostname in _LOCAL_HOSTS):
            raise ValueError("base_url must use https (http is allowed only for a local server)")
        self._key = api_key.strip()
        if not self._key.isascii() or any(c.isspace() for c in self._key):
            raise ValueError("the API key contains spaces or unexpected characters; paste it again")
        self.base_url = base_url.rstrip("/")
        self.max_cost = max_cost
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.retries = retries
        self._sleep = sleep
        self._opener = urllib.request.build_opener(_NoRedirect)
        self.cost = 0.0
        self.calls = 0
        self.unpriced_calls = 0  # replies that did not report a cost
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def is_openrouter(self) -> bool:
        return urlsplit(self.base_url).hostname == "openrouter.ai"

    # ----- HTTP ------------------------------------------------------------
    def _redact(self, text: str) -> str:
        return text.replace(self._key, "[key]") if self._key else text

    def _send(self, path: str, payload: dict | None = None) -> dict:
        headers = {"Content-Type": "application/json", "X-Title": "rl-env"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        with self._opener.open(request, timeout=self.timeout) as response:
            body = json.loads(response.read())
        if not isinstance(body, dict):
            raise ValueError("the API returned something other than a JSON object")
        return body

    def _classify(self, code: int, message: str, metadata: dict) -> ApiError | None:
        """Return the error to raise, or None if the request should be retried."""
        text = self._redact(f"HTTP {code}: {message}")[:400]
        if code == 401:
            return FatalApiError(f"{text}\nThe API key was refused. It may be mistyped, disabled or expired.")
        if code == 402:
            if metadata.get("limit_source") == "openrouter_in_flight_budget":
                return None
            return FatalApiError(f"{text}\nThe account or key is out of credit.")
        if code == 403 and "limit" in message.lower():
            return FatalApiError(f"{text}\nThe key's credit limit is used up.")
        if code in _RETRYABLE:
            return None
        return ModelUnavailable(text)

    def _request(self, path: str, payload: dict | None = None) -> dict:
        last = ""
        for attempt in range(self.retries + 1):
            wait = 2.0 * 2**attempt
            try:
                body = self._send(path, payload)
                error = _error_in_body(body)
                if error is None:
                    return body
                code, message, metadata = error
            except urllib.error.HTTPError as exc:
                code, message, metadata = _read_http_error(exc)
                wait = _retry_after(exc.headers.get("Retry-After"), wait)
            except (OSError, ValueError) as exc:  # network failure, timeout or broken JSON
                code, message, metadata = 503, f"{type(exc).__name__}: {exc}", {}
            failure = self._classify(code, message, metadata)
            if failure is not None:
                raise failure
            last = self._redact(f"HTTP {code}: {message}")[:400]
            if attempt < self.retries:
                self._sleep(min(wait, _MAX_WAIT_SECONDS))
        raise ApiError(f"gave up after {self.retries + 1} attempts. Last error: {last}")

    # ----- API -------------------------------------------------------------
    def key_info(self) -> dict:
        """OpenRouter only: the key's remaining limit and expiry date. Costs nothing."""
        data = self._request("/key").get("data")
        return data if isinstance(data, dict) else {}

    def chat(self, model: str, messages: list[dict[str, str]]) -> str:
        if self.max_cost is not None and self.cost >= self.max_cost:
            raise BudgetExceeded(f"spending cap of ${self.max_cost:.2f} reached (${self.cost:.4f} spent)")
        payload: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = self._request("/chat/completions", payload)
        self._record(body.get("usage"))
        try:
            content = body["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ApiError("the API reply had no message in it") from None
        if isinstance(content, list):  # some servers return a list of text parts
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return content if isinstance(content, str) else ""

    def _record(self, usage: Any) -> None:
        usage = usage if isinstance(usage, dict) else {}
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)):
            self.cost += float(cost)
        else:
            self.unpriced_calls += 1


def _error_fields(error: Any, default_code: int) -> tuple[int, str, dict]:
    if not isinstance(error, dict):
        return default_code, str(error), {}
    code = error.get("code")
    metadata = error.get("metadata")
    return (
        code if isinstance(code, int) else default_code,
        str(error.get("message", "unknown error")),
        metadata if isinstance(metadata, dict) else {},
    )


def _error_in_body(body: dict) -> tuple[int, str, dict] | None:
    """Errors can arrive inside an HTTP 200 reply, at the top level or in a choice."""
    if body.get("error"):
        return _error_fields(body["error"], 502)
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict) and choices[0].get("error"):
        return _error_fields(choices[0]["error"], 502)
    return None


def _read_http_error(exc: urllib.error.HTTPError) -> tuple[int, str, dict]:
    try:
        raw = exc.read(20_000).decode("utf-8", errors="replace")
    except OSError:
        raw = ""
    try:
        body = json.loads(raw)
        _code, message, metadata = _error_fields(body.get("error", raw), exc.code)
        return exc.code, message, metadata
    except (ValueError, AttributeError):
        return exc.code, raw[:200] or str(exc.reason), {}


def _retry_after(header: str | None, default: float) -> float:
    try:
        return max(0.0, float(header)) if header else default
    except ValueError:
        return default


class LLMPolicy:
    """A policy backed by a chat model. It keeps the conversation, so use one per episode."""

    def __init__(self, client: ChatClient, model: str):
        self.client = client
        self.model = model
        self.messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def __call__(self, obs: str) -> str:
        self.messages.append({"role": "user", "content": obs})
        reply = self.client.chat(self.model, self.messages)
        # Some providers reject empty assistant messages, so record a placeholder instead.
        self.messages.append({"role": "assistant", "content": reply or "(empty reply)"})
        return reply
