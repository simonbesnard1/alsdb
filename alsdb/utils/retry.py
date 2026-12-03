# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""One retry policy for the S3 calls of alsdb (TileDB arrays and Zarr stores).

Some S3 failures pass if the call is simply made again, and the libraries
below alsdb do not retry them:

- Ceph answers overload with HTTP 429 or 503 without an error code that
  TileDB's AWS SDK retry logic recognises;
- a read whose body stalls after the response headers ("curlCode: 28 ...
  Operation too slow") fails at once: the SDK retries a request, not the
  reading of its body (PNOA H30 on 2026-12-02: 8 product jobs lost this way
  while opening the array).

Errors that cannot pass by waiting (a missing array or file, a schema
mismatch, a CRS mismatch, a damaged LAZ) are raised at once.

Every attempt is itself bounded by the S3 timeouts of the TileDB context
(``vfs.s3.request_timeout_ms``) or of botocore, and the waits between
attempts double from ``first_wait``: with the defaults a call that keeps
failing raises after 6 attempts and 155 s of waiting.

A retried call made inside another one (an array open inside a retried
query) is attempted once: only the outermost call retries, so the attempts
do not multiply.
"""

from __future__ import annotations

import functools
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

TRIES = 6
FIRST_WAIT = 5.0

# What S3 transient failures look like in TileDB, s3fs and botocore messages.
# HTTP codes only next to "Response Code" or "HTTP": PNOA file names hold
# numbers such as 4429.
_TRANSIENT = re.compile(
    r"Response Code: (429|5\d\d)\b|HTTP (429|5\d\d)\b"
    r"|Too Many Requests|SlowDown|TooManyRequests|Throttl"
    r"|Service ?Unavailable|InternalError|RequestTimeout|Request Timeout"
    r"|curlCode|Could not connect|Timeout was reached|timed out"
    r"|Connection reset|Connection was closed|Connection aborted|Broken pipe"
)

# OSError subclasses that state a fact about the store, not a failed request.
_PERMANENT = (FileNotFoundError, FileExistsError, PermissionError, IsADirectoryError,
              NotADirectoryError)  # fmt: skip

_state = threading.local()
_sleep = time.sleep  # tests replace this


def is_transient(exc: BaseException) -> bool:
    """Whether *exc* is an S3 failure that may pass when the call is repeated."""
    if isinstance(exc, _PERMANENT):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return bool(_TRANSIENT.search(str(exc)))


def retry_transient(
    fn: Callable[..., T],
    *args,
    what: str | None = None,
    tries: int = TRIES,
    first_wait: float = FIRST_WAIT,
    **kwargs,
) -> T:
    """Call ``fn(*args, **kwargs)``, repeating it after transient S3 failures.

    Only for calls that can be repeated safely: reads, opens, metadata
    writes of a fixed value, consolidation. Raises the last error after
    *tries* attempts, and any other error at once.
    """
    if getattr(_state, "active", False):  # an outer call retries the whole operation
        return fn(*args, **kwargs)
    _state.active = True
    try:
        for attempt in range(tries):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt == tries - 1 or not is_transient(exc):
                    raise
                wait = first_wait * 2**attempt
                logger.warning(
                    "%s failed (try %d/%d: %s); retry in %.0f s",
                    what or getattr(fn, "__qualname__", "S3 call"),
                    attempt + 1,
                    tries,
                    str(exc)[:200],
                    wait,
                )
                _sleep(wait)
        raise AssertionError("unreachable")
    finally:
        _state.active = False


def retrying(what: str | None = None, **options) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Retry the decorated function like :func:`retry_transient` (S3 calls only)."""

    def decorate(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return retry_transient(fn, *args, what=what or fn.__qualname__, **options, **kwargs)

        return wrapper

    return decorate
