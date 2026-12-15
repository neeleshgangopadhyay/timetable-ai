r"""
A minimal chat client, provider-agnostic and dependency-free.

WHY NOT AN SDK. Three reasons, in order of weight.

  1. The managed-Windows constraint. Every dependency is a wheel that might not
     build on Python 3.14, and this project's standing rule has been to install
     the minimum as late as possible. `urllib.request` is in the standard
     library and cannot fail to install.

  2. Phase 7c needs the instrumentation anyway. Latency percentiles, token
     counts, cost per request, timeout and retry rates — those are the metrics
     the eval harness reports, and wrapping an SDK to collect them is more code
     than making the call directly.

  3. Provider independence comes free. Groq, OpenRouter, Google's Gemini
     endpoint and OpenAI all speak the same chat-completions shape, so one
     request body plus a configurable base URL reaches any of them. Switching
     provider is two environment variables, not a rewrite.

THE PRICE OF ROLLING YOUR OWN, PAID ON 2026-12-15. An SDK sets a User-Agent for
you. urllib sends "Python-urllib/3.x", and Cloudflare — which fronts
api.groq.com — rejects that signature with 403 before the request reaches the
API at all, so a perfectly good key looks revoked. Hence USER_AGENT below and
the test that asserts it is actually sent. This is the real trade: no
dependency, but every convenience an SDK provides has to be provided here, and
you find out which ones those are by hitting them.

WHAT THIS DELIBERATELY DOES. Retries 429 and 5xx with exponential backoff and
jitter, because rate limits are the normal case on a free tier. Fails fast on
every other 4xx, because retrying a malformed request burns quota and hides the
bug. Times out explicitly. And reports the provider's own error text — JSON or
not — because a bare status line is not a diagnosis.

Configure with a git-ignored .env file in the repo root:
    LLM_API_KEY=...
Base URL and model fall back to the defaults below, so for Groq the key alone
is enough. An environment variable always overrides the file.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

# Load-bearing, not cosmetic. See the module docstring: without this, Cloudflare
# returns 403 to urllib's default signature before Groq sees the key. Naming the
# project and linking to it is also simply what a courteous HTTP client does —
# it tells an operator who is calling them and where to complain.
USER_AGENT = "timetable-ai/0.1 (+https://github.com/neeleshgangopadhyay/timetable-ai)"


def _load_dotenv(path: str | Path = ".env") -> None:
    """
    Load KEY=value pairs from a .env file into the environment.

    Twenty lines of standard library instead of python-dotenv, for the same
    reason the HTTP client is urllib: a dependency whose entire job is
    splitting on "=" is not worth a wheel that might not build here.

    An existing environment variable always WINS over the file. That
    precedence is deliberate, and it is what makes this safe to call
    unconditionally: in Docker or CI the real secret arrives through the
    environment, and a stale .env someone forgot to delete must not silently
    override it. The file is a developer convenience; the environment is the
    deployment truth.

    A missing or unreadable file is not an error — it is the normal case on a
    machine that configures the environment directly.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class LlmError(RuntimeError):
    """A call that failed in a way retrying will not fix, or ran out of attempts."""


@dataclass
class ChatReply:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    attempts: int = 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LlmStats:
    """Accumulated across calls. This is Phase 7c's second metric family."""

    calls: int = 0
    failures: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    latencies: list[float] = field(default_factory=list)

    def record(self, reply: ChatReply) -> None:
        self.calls += 1
        self.retries += reply.attempts - 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.seconds += reply.seconds
        self.latencies.append(reply.seconds)

    def percentile(self, p: float) -> float:
        """
        Nearest-rank percentile. No numpy, and no interpolation: with a handful
        of samples an interpolated p95 is a fiction, whereas nearest-rank at
        least names a request that actually happened.

        The rank is a CEILING, not a round. Written with round() first, and a
        test caught it: Python rounds half to even, so round(2.5) is 2, which
        makes the p50 of five samples the second-smallest instead of the
        middle one. Percentile definitions use ceil(p/100 * n) precisely to
        avoid that class of off-by-one.
        """
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        rank = math.ceil(p / 100 * len(ordered))
        index = max(0, min(len(ordered) - 1, rank - 1))
        return ordered[index]

    def __str__(self) -> str:
        return (
            f"calls={self.calls} failures={self.failures} retries={self.retries} "
            f"tokens={self.prompt_tokens}+{self.completion_tokens} "
            f"p50={self.percentile(50):.2f}s p95={self.percentile(95):.2f}s"
        )


class ChatClient(Protocol):
    """
    The seam between the project and any language model.

    Narrow on purpose: one method, plain strings in and out. Everything that
    makes the explanation layer trustworthy — prompt construction, response
    parsing, faithfulness checking, fix validation — sits on this side of the
    seam and is testable without a network.
    """

    def complete(self, system: str, user: str) -> ChatReply: ...


class FakeChatClient:
    """
    A scripted client for tests. Not a mock of an SDK — a real implementation of
    the same interface, so tests written against it exercise the actual parsing
    and verification code rather than a stand-in for it.

    Pass a list of replies to hand out in order, or a callable for responses
    that depend on the prompt.
    """

    def __init__(self, replies: list[str] | Callable[[str, str], str]) -> None:
        self._replies = replies
        self._index = 0
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> ChatReply:
        self.prompts.append((system, user))
        if callable(self._replies):
            text = self._replies(system, user)
        else:
            if self._index >= len(self._replies):
                raise LlmError("FakeChatClient ran out of scripted replies")
            text = self._replies[self._index]
            self._index += 1
        return ChatReply(
            text=text,
            model="fake",
            prompt_tokens=len(system.split()) + len(user.split()),
            completion_tokens=len(text.split()),
            seconds=0.0,
        )


class HttpChatClient:
    """OpenAI-compatible chat completions over the standard library."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = "",
        timeout: float = 30.0,
        max_attempts: int = 3,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        user_agent: str = USER_AGENT,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., object] = urllib.request.urlopen,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_attempts = max_attempts
        # Zero by default: this feeds an eval harness, and a component whose
        # output changes run to run cannot be benchmarked.
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.user_agent = user_agent
        self._sleep = sleep
        self._opener = opener      # injected so tests can stub the transport

    @classmethod
    def from_env(cls, **overrides) -> HttpChatClient:
        _load_dotenv()
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LlmError(
                "LLM_API_KEY is not set. Put it in a .env file (git-ignored) or "
                "set it in the environment. Any OpenAI-compatible provider works — "
                "set LLM_BASE_URL and LLM_MODEL to match it."
            )
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
            api_key=key,
            **overrides,
        )

    def complete(self, system: str, user: str) -> ChatReply:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")

        started = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": self.user_agent,
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return self._parse(payload, time.perf_counter() - started, attempt)

            except urllib.error.HTTPError as exc:
                last_error = exc
                # 429 means "too fast", 5xx means "my fault" — both worth
                # retrying. Any other 4xx means the request itself is wrong, and
                # sending it again only burns quota while hiding the bug.
                if exc.code != 429 and exc.code < 500:
                    raise LlmError(
                        f"HTTP {exc.code} from provider: {exc.reason}"
                        f"{self._provider_message(exc)}"
                    ) from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc

            if attempt < self.max_attempts:
                # Exponential backoff with jitter. The jitter matters once more
                # than one request is in flight: without it, everything that got
                # rate-limited together retries together and gets limited again.
                self._sleep(min(8.0, 2.0 ** (attempt - 1)) * (0.5 + random.random()))

        raise LlmError(
            f"giving up after {self.max_attempts} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _provider_message(exc: urllib.error.HTTPError) -> str:
        """
        Pull whatever explanation the far end offered out of an error response.

        Returns JSON's error.message when the body is Groq's own format, and
        the RAW TEXT otherwise. That fallback is the whole lesson of the 1010
        incident: the first version of this method parsed JSON and returned ""
        for anything else, so a Cloudflare body reading "error code: 1010" —
        the one string that named the cause — was silently discarded, and a
        solved problem looked like a mystery for two more rounds.

        Do not narrow this back to JSON only. The errors worth diagnosing are
        precisely the ones that did not come from the service you were aiming
        at, and those never arrive in its format.

        The broad except is deliberate: failing to read a diagnostic must never
        mask the error being diagnosed.
        """
        try:
            raw = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""
        if not raw:
            return ""

        try:
            payload = json.loads(raw)
        except ValueError:
            return f" — {raw[:200]}"

        detail = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(detail, dict):
            detail = detail.get("message")
        return f" — {detail}" if detail else f" — {raw[:200]}"

    def _parse(self, payload: dict, seconds: float, attempts: int) -> ChatReply:
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"unexpected response shape: {payload}") from exc

        usage = payload.get("usage") or {}
        return ChatReply(
            text=text or "",
            model=payload.get("model", self.model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            seconds=seconds,
            attempts=attempts,
        )