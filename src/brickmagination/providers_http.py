"""Shared JSON-over-HTTPS POST with retries for the Anthropic and OpenAI adapters (urllib only, no dependencies).

Every adapter takes an optional `transport` callable with the signature of `post_json` minus the retry settings, so
tests can replace the network with a fake. Secrets are redacted from error text. Redirects are never followed (the key header
would go with them), and the URL must be https or a local http address (see providers.check_base_url).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable

from . import providers
from .progress import progress
from .providers import ApiKeyError, ProviderError, attempt_timeout, check_base_url, redact

TRANSIENT = (429, 500, 502, 503, 504, 529)  # 529 is Anthropic's "overloaded"
KEY_REJECTED = ("authentication_error", "invalid_api_key", "invalid_x_api_key")  # error codes in a 401/403 body


def post_json(url: str, headers: dict, body: dict, *, timeout: float = 900, retries: int = 3, deadline: float | None = None,
              label: str = "", secret: str = "", auth_message: str = "") -> dict:
    """POST `body` as JSON and return the parsed reply. HTTP 401, or 403 with a key-rejected error code, raises
    ApiKeyError(auth_message). Transient errors (429, 5xx, 529, network, a reply that is not JSON) are retried with backoff;
    with a deadline (time.time() value) each attempt's timeout is capped to the time left and no retry starts past it. Other
    4xx errors (and any redirect) fail at once."""
    url = check_base_url(url)
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    except ValueError as e:
        raise ProviderError(f"{label}: the request could not be built: {redact(str(e), secret)}") from None
    last = ""
    for attempt in range(retries + 1):
        t = attempt_timeout(timeout, deadline)
        try:
            with providers.open_url(req, t) as r:
                raw = r.read()
            try:
                return json.loads(raw)
            except ValueError:  # a 200 whose body is not JSON (a proxy or captive-portal page): retried
                last = "the reply was not valid JSON"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {redact(e.read().decode(errors='replace'), secret)[:1500]}"
            if e.code == 401 or (e.code == 403 and any(k in last for k in KEY_REJECTED)):
                raise ApiKeyError(auth_message or "the API key was rejected") from None
            if e.code not in TRANSIENT:
                break
        except ValueError as e:  # the request itself is malformed (bad header value): retrying cannot help
            raise ProviderError(f"{label}: the request could not be sent: {redact(str(e), secret)}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"network error: {e}"
        if attempt >= retries:
            break  # no sleep after the final attempt
        if deadline is not None and time.time() + 2 * 2**attempt >= deadline:
            last += " (wall-clock deadline reached, not retrying)"
            break
        progress(label or 'api', f"request failed ({last.split(':', 1)[0][:40]}); retrying in {2 * 2**attempt}s "
                 f"(attempt {attempt + 2} of {retries + 1})")
        time.sleep(2 * 2**attempt)
    raise ProviderError(f"{label}: {redact(last, secret)}")


Transport = Callable[..., dict]
