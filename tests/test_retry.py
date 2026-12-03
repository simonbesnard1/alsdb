# SPDX-License-Identifier: EUPL-1.2
"""One retry policy for S3 calls: transient failures are retried, the rest raised at once."""

import numpy as np
import pytest
import tiledb

from alsdb.core.alsdatabase import ALSDatabase
from alsdb.utils import retry
from alsdb.utils.retry import is_transient, retry_transient, retrying
from tests.conftest import CRS, SCHEMA_CFG, YEAR, _make_synthetic_points

# Messages as TileDB, s3fs and the PNOA runs reported them.
STALLED_BODY = (
    "[TileDB::Array] Error: VFS parallel read error 's3://b/h30/__commits/x.con'; S3: Failed to "
    "read S3 object [Error Type: 99] [HTTP Response Code: 206] : curlCode: 28, Timeout was "
    "reached; Details: Operation too slow. Less than 1 bytes/sec transferred the last 60 seconds"
)
THROTTLED = "S3: Cannot retrieve S3 object size [HTTP Response Code: 429]"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    waits = []
    monkeypatch.setattr(retry, "_sleep", waits.append)
    return waits


def failing(errors, result="ok"):
    """A call that raises *errors* one after the other, then returns *result*."""
    errors = list(errors)
    calls = []

    def fn(*args, **kwargs):
        calls.append((args, kwargs))
        if errors:
            raise errors.pop(0)
        return result

    fn.calls = calls
    return fn


@pytest.mark.parametrize(
    "exc",
    [
        tiledb.TileDBError(STALLED_BODY),
        tiledb.TileDBError(THROTTLED),
        OSError("An error occurred (SlowDown) when calling the PutObject operation"),
        OSError("[Errno 5] An error occurred (ServiceUnavailable)"),
        ConnectionResetError("Connection reset by peer"),
        TimeoutError(),
    ],
)
def test_transient_s3_failures_are_recognised(exc):
    assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        tiledb.TileDBError("[TileDB::Array] Error: Cannot open array; Array does not exist"),
        tiledb.TileDBError("schema mismatch"),
        ValueError("CRS mismatch: 'PNOA_2024_BAL_600-4429_H31_NPC03.laz' reports EPSG:25831"),
        FileNotFoundError("s3://bucket/store.zarr/chm"),
        PermissionError("Access Denied"),
    ],
)
def test_lasting_errors_are_not_retried(exc):
    assert not is_transient(exc)
    fn = failing([exc])
    with pytest.raises(type(exc)):
        retry_transient(fn)
    assert len(fn.calls) == 1


def test_a_transient_failure_is_retried_with_doubling_waits(no_waiting):
    fn = failing([tiledb.TileDBError(THROTTLED)] * 3)
    assert retry_transient(fn, 1, key="v", first_wait=2.0) == "ok"
    assert fn.calls == [((1,), {"key": "v"})] * 4
    assert no_waiting == [2.0, 4.0, 8.0]


def test_a_failure_that_lasts_is_raised_after_the_last_try(no_waiting):
    fn = failing([tiledb.TileDBError(STALLED_BODY)] * 10)
    with pytest.raises(tiledb.TileDBError, match="Timeout was reached"):
        retry_transient(fn, tries=4)
    assert len(fn.calls) == 4 and len(no_waiting) == 3


def test_only_the_outermost_call_retries():
    """A retried open inside a retried query: 6 x 6 attempts otherwise."""
    inner = failing([tiledb.TileDBError(THROTTLED)] * 100)
    outer_calls = []

    @retrying(tries=3)
    def outer():
        outer_calls.append(1)
        return retry_transient(inner)

    with pytest.raises(tiledb.TileDBError):
        outer()
    assert len(outer_calls) == 3 and len(inner.calls) == 3
    # and after it, a call on its own retries again
    single = failing([tiledb.TileDBError(THROTTLED)])
    assert retry_transient(single) == "ok" and len(single.calls) == 2


def test_array_reads_and_writes_retry_a_stalled_s3_read(tmp_path, monkeypatch):
    """The PNOA case: the first open of a product job failed on one stalled read."""
    db = ALSDatabase(storage_type="local", uri=str(tmp_path / "arr"), schema_cfg=SCHEMA_CFG)
    x, y, attrs = _make_synthetic_points(np.random.default_rng(0))
    db.write(x, y, YEAR, attrs, crs=CRS)
    real = tiledb.open
    stalls = {"n": 0}

    def stalling_open(*args, **kwargs):
        if stalls["n"]:
            stalls["n"] -= 1
            raise tiledb.TileDBError(STALLED_BODY)
        return real(*args, **kwargs)

    monkeypatch.setattr(tiledb, "open", stalling_open)
    fresh = ALSDatabase(storage_type="local", uri=db.array_uri)
    for call in (
        lambda: fresh.open("r").close(),
        fresh.stored_crs,
        fresh.load_manifest,
        lambda: fresh._write_metadata("note", "x"),
    ):
        stalls["n"] = 2
        call()
        assert stalls["n"] == 0
    assert fresh.stored_crs() == CRS
