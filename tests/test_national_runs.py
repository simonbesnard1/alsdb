# SPDX-License-Identifier: EUPL-1.2
"""Trimmed schemas, integer Z, tile-by-index and product runs split into parts (multi-job)."""

import json
from pathlib import Path

import numpy as np
import pytest
import tiledb

from alsdb.core.alsdatabase import ALSDatabase
from alsdb.methods._grid import GridSpec
from alsdb.products._tiling import query_to_array
from alsdb.products.chm import compute_all, compute_dtm
from alsdb.storage.zarr_store import ALSZarrStore
from alsdb.utils.schema import TileDBSchemaConfig
from tests.conftest import BBOX, CRS, SCHEMA_CFG, YEAR, _make_synthetic_points

KEEP = ("Z", "Intensity", "ReturnNumber", "NumberOfReturns", "Classification", "ScanAngleRank",
        "Withheld", "Overlap")  # fmt: skip


def _array(tmp_path, name, **schema):
    cfg = TileDBSchemaConfig(**{**SCHEMA_CFG.__dict__, **schema})
    db = ALSDatabase(storage_type="local", uri=str(tmp_path / name), schema_cfg=cfg)
    x, y, attrs = _make_synthetic_points(np.random.default_rng(0))
    attrs["Z"] = np.round(attrs["Z"] / 0.01) * 0.01  # LAS coordinates: multiples of the scale
    attrs["GpsTime"] = np.arange(len(x), dtype=float)
    db.write(x, y, YEAR, attrs, crs=CRS)
    return db, x, y, attrs


def test_trimmed_schema_stores_only_the_kept_fields_and_reads_the_rest_as_zeros(tmp_path):
    db, x, _, _ = _array(tmp_path, "trim", attributes=KEEP)
    with tiledb.open(db.array_uri) as arr:
        assert [arr.schema.attr(i).name for i in range(arr.schema.nattr)] == list(KEEP)
    pts = query_to_array(db, BBOX, YEAR, attributes=("Z", "Classification", "GpsTime"))
    assert len(pts) == len(x)
    assert (pts["GpsTime"] == 0).all()  # not stored
    assert np.isin(pts["Classification"], (2, 3)).all()
    with pytest.raises(ValueError, match="Unknown LAS attributes"):
        TileDBSchemaConfig(attributes=("Z", "Nonsense"))  # caught when the schema is built
        from alsdb.utils.schema import create_schema

        create_schema(TileDBSchemaConfig(attributes=("Z", "Nonsense")))


def test_integer_z_reads_back_bit_identical(tmp_path):
    db, *_ = _array(tmp_path, "zint", attributes=KEEP, z_scale=0.001)
    full, *_ = _array(tmp_path, "full")
    a = np.sort(query_to_array(db, BBOX, YEAR, attributes=("Z",))["Z"])
    b = np.sort(query_to_array(full, BBOX, YEAR, attributes=("Z",))["Z"])
    assert np.array_equal(a, b)


def test_products_are_identical_on_a_trimmed_array(tmp_path):
    full, *_ = _array(tmp_path, "full")
    trim, *_ = _array(tmp_path, "trim", attributes=KEEP, z_scale=0.001)
    out = {}
    for name, db in (("full", full), ("trim", trim)):
        store = ALSZarrStore(str(tmp_path / f"{name}.zarr"))
        compute_all(db, store, resolution=1.0, bbox=BBOX, year=YEAR, tile_size=250.0, method="spikefree"
                    if _spikefree() else "pitfree")  # fmt: skip
        ds = store.to_dataset(1.0)
        out[name] = {v: ds[v].values for v in ("dtm", "chm")}
    for v in ("dtm", "chm"):
        assert np.array_equal(out["full"][v], out["trim"][v], equal_nan=True)


def _spikefree():
    try:
        from alsdb.methods import _spikefree_native  # noqa: F401
    except ImportError:
        return False
    return True


def test_tile_by_index_matches_the_tile_listing():
    grid = GridSpec.from_bbox((0.0, 0.0, 1234.0, 987.0), 1.0)
    listed = list(grid.tiles(250.0, 50.0))
    assert grid.tile_layout(250.0) == (4, 5) and len(listed) == 20
    for i, t in enumerate(listed):
        assert grid.tile(i, 250.0, 50.0) == t
    with pytest.raises(IndexError):
        grid.tile(20, 250.0)


def _open(tmp_path, name="shared.zarr"):
    return ALSZarrStore(str(tmp_path / name))  # a fresh handle, as on another node


def test_parts_fill_one_store_like_a_single_run_and_the_last_closes_it(provider, tmp_path):
    common = {"resolution": 1.0, "bbox": BBOX, "year": YEAR, "tile_size": 250.0}
    single = _open(tmp_path, "single.zarr")
    compute_dtm(provider, single, **common)
    for i in (2, 0):  # out of order, as Slurm starts them
        compute_dtm(provider, _open(tmp_path), **common, part=(i, 3))
    store = _open(tmp_path)
    assert store.run_record("dtm", 1.0, YEAR)["status"] == "running"
    assert YEAR not in store._root["1m"]["dtm"].attrs["data_years"]
    compute_dtm(provider, _open(tmp_path), **{**common, "bbox": None}, part=(1, 3))  # store grid
    final = _open(tmp_path)
    assert final.run_record("dtm", 1.0, YEAR)["status"] == "complete"
    assert YEAR in final._root["1m"]["dtm"].attrs["data_years"]
    a = single.to_dataset(1.0)["dtm"].values
    assert np.isfinite(a).any()
    assert np.array_equal(a, final.to_dataset(1.0)["dtm"].values, equal_nan=True)
    assert final.completed_tiles("dtm", 1.0, YEAR) == set(range(16))
    compute_dtm(provider, _open(tmp_path), **common, part=(0, 3))  # rerun: nothing to do
    assert np.array_equal(a, _open(tmp_path).to_dataset(1.0)["dtm"].values, equal_nan=True)


def test_a_part_with_other_settings_never_counts_the_tiles_of_another_run(provider, tmp_path):
    common = {"resolution": 1.0, "bbox": BBOX, "year": YEAR, "tile_size": 250.0}
    compute_dtm(provider, _open(tmp_path), **common, part=(0, 2))
    compute_dtm(provider, _open(tmp_path), **common, part=(1, 2), dtm_method="idw")
    store = _open(tmp_path)
    assert store.run_record("dtm", 1.0, YEAR)["status"] == "running"  # neither run is whole
    compute_dtm(provider, _open(tmp_path), **common, part=(0, 2), dtm_method="idw")
    assert _open(tmp_path).run_record("dtm", 1.0, YEAR)["status"] == "complete"
    single = _open(tmp_path, "single.zarr")
    compute_dtm(provider, single, **common, dtm_method="idw")
    assert np.array_equal(single.to_dataset(1.0)["dtm"].values,
                          _open(tmp_path).to_dataset(1.0)["dtm"].values, equal_nan=True)  # fmt: skip


def test_overwrite_is_refused_with_parts(provider, tmp_path):
    with pytest.raises(ValueError, match="overwrite=True clears the year"):
        compute_dtm(provider, _open(tmp_path), resolution=1.0, bbox=BBOX, year=YEAR,
                    tile_size=250.0, part=(0, 2), overwrite=True)  # fmt: skip


def test_jobs_of_different_years_build_the_same_time_axis(provider, tmp_path):
    compute_dtm(provider, _open(tmp_path), resolution=1.0, bbox=BBOX, year=YEAR, tile_size=250.0)
    a, b = _open(tmp_path), _open(tmp_path)  # both opened before either adds a year
    years = [YEAR + 2, YEAR + 1, YEAR]
    a.prepare_tile_writes(["dtm"], 1.0, YEAR + 1, years=years)
    b.prepare_tile_writes(["dtm"], 1.0, YEAR + 2, years=years)
    group = _open(tmp_path)._root["1m"]
    assert list(group["time"][:]) == [YEAR, YEAR + 1, YEAR + 2]
    assert group["dtm"].shape[0] == 3


def test_year_tiles_come_from_the_manifest_and_parts_share_them():
    from alsdb.products._tiling import split_part, year_tiles

    manifest = {
        "a.laz": {
            "status": "ok",
            "year": 2023,
            "n_points": 5,
            "bbox": [0, 500, 1000, 1000],
        },
        "b.laz": {
            "status": "ok",
            "year": 2023,
            "n_points": 5,
            "bbox": [1500, 0, 1999, 499],
        },
        "c.laz": {"status": "ok", "year": 2024, "n_points": 5, "bbox": [0, 0, 2000, 1000]},
        "d.laz": {"status": "failed", "year": 2023, "bbox": [0, 0, 2000, 1000]},
    }

    grid = GridSpec.from_bbox((0.0, 0.0, 2000.0, 1000.0), 1.0)  # 2 x 4 tiles of 500 m
    assert year_tiles(manifest, grid, 500.0, 2023) == [0, 1, 7]  # edges exclusive
    assert year_tiles(manifest, grid, 500.0, 2024) == list(range(8))
    assert year_tiles({}, grid, 500.0, 2023) is None
    shares = [split_part(range(8), 4, (i, 3)) for i in range(3)]
    assert sorted(t for share in shares for t in share) == list(range(8)) and [
        len(x) for x in shares
    ] == [2, 3, 3]
    with pytest.raises(ValueError):
        split_part(range(8), 4, (3, 3))


def test_array_exists_lists_the_schema_instead_of_opening_the_array(tmp_path, monkeypatch):
    """On S3 every open reads all unconsolidated fragment metadata (HTTP 429 at scale)."""
    db, *_ = _array(tmp_path, "exists")
    fresh = ALSDatabase(storage_type="local", uri=db.array_uri)
    opened = []
    real = tiledb.open
    monkeypatch.setattr(tiledb, "open", lambda *a, **k: opened.append(a) or real(*a, **k))
    assert fresh.array_exists() and fresh.array_exists()
    assert opened == []
    assert not ALSDatabase(storage_type="local", uri=str(tmp_path / "missing")).array_exists()


def test_ingest_without_consolidation_leaves_the_metadata_unconsolidated(tmp_path):
    import glob

    files = sorted(glob.glob("data/example_als/PNOA_2021_*.laz"))
    if not files:
        pytest.skip("sample PNOA tile not available")
    from alsdb.core.alstile import ALSTile

    db = ALSDatabase(storage_type="local", uri=str(tmp_path / "noc"), schema_cfg=SCHEMA_CFG)
    db.create(crs=ALSTile(files[0]).target_crs)  # the sample reports EPSG:3042
    db.ingest_many(files, consolidate=False)
    commits = tmp_path / "noc" / "__commits"
    assert not list(commits.glob("*.con")), "no consolidated commits written"
    db.ingest_many(files, overwrite=False)  # already ingested: skipped, nothing written
    assert db.load_manifest()[Path(files[0]).name]["status"] == "ok"


def test_new_input_starts_a_new_run_but_never_replaces_a_completed_one(tmp_path):
    db, *_ = _array(tmp_path, "rereg")
    common = {"resolution": 1.0, "bbox": BBOX, "year": YEAR, "tile_size": 250.0}
    compute_dtm(db, _open(tmp_path), **common, part=(0, 2))
    x, y, attrs = _make_synthetic_points(np.random.default_rng(1))  # more input: new fragments
    db.write(x[:10], y[:10], YEAR, {k: v[:10] for k, v in attrs.items()})
    compute_dtm(db, _open(tmp_path), **common, part=(1, 2))  # a new run: part 0 is stale
    store = _open(tmp_path)
    assert store.run_record("dtm", 1.0, YEAR)["status"] == "running"
    assert len(store.completed_tiles("dtm", 1.0, YEAR)) == 8
    compute_dtm(db, _open(tmp_path), **common, part=(0, 2))
    assert _open(tmp_path).run_record("dtm", 1.0, YEAR)["status"] == "complete"
    db.write(x[10:20], y[10:20], YEAR, {k: v[10:20] for k, v in attrs.items()})
    with pytest.raises(ValueError, match="different processing configuration"):
        compute_dtm(db, _open(tmp_path), **common, part=(0, 2))  # completed: kept unless overwrite


def test_an_integer_bbox_keeps_the_points_of_its_last_metre(tmp_path):
    """tiledb-py slices integers half-open: (x0, y0, x1, y1) as ints lost x1 - 1 < X <= x1."""
    db, *_ = _array(tmp_path, "edges")
    x0, y0 = int(BBOX[0]), int(BBOX[1])
    xs = np.array([x0 + 10.0, x0 + 99.5, x0 + 100.0, x0 + 50.0])  # last metre and the edge itself
    ys = np.array([y0 + 10.0, y0 + 50.0, y0 + 50.0, y0 + 99.7])
    attrs = {"Z": np.full(4, 100.0), "Classification": np.full(4, 5, np.uint8)}
    db.write(xs, ys, YEAR + 1, attrs)
    box = (x0, y0, x0 + 100, y0 + 100)
    ints = query_to_array(db, box, YEAR + 1, attributes=("Z",))
    floats = query_to_array(db, tuple(map(float, box)), YEAR + 1, attributes=("Z",))
    assert len(ints) == len(floats) == 4


def test_tile_queries_retry_s3_throttling_but_not_other_errors(tmp_path, monkeypatch):
    from alsdb.utils import retry

    db, x, *_ = _array(tmp_path, "throttle")
    real_open = db.open
    failures = {"n": 2}

    def flaky(mode="r"):
        if failures["n"]:
            failures["n"] -= 1
            raise tiledb.TileDBError("S3: Cannot retrieve S3 object size [HTTP Response Code: 429]")
        return real_open(mode)

    monkeypatch.setattr(db, "open", flaky)
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    pts = query_to_array(db, BBOX, YEAR, attributes=("Z",))
    assert len(pts) == len(x) and failures["n"] == 0

    monkeypatch.setattr(
        db, "open", lambda mode="r": (_ for _ in ()).throw(tiledb.TileDBError("schema mismatch"))
    )
    with pytest.raises(tiledb.TileDBError, match="schema mismatch"):
        query_to_array(db, BBOX, YEAR, attributes=("Z",))


def test_input_revision_lists_fragment_names_instead_of_reading_their_metadata(
    tmp_path, monkeypatch
):
    """array_fragments reads every fragment's metadata: 546 s for 63,118 fragments on S3."""
    from alsdb.products._surfaces import input_revision

    db, x, y, attrs = _array(tmp_path, "revision")
    monkeypatch.setattr(
        tiledb, "array_fragments", lambda *a, **k: pytest.fail("reads fragment metadata")
    )
    before = input_revision(db)
    db.consolidate(mode="fragment_meta")
    db.consolidate(mode="commits")
    assert input_revision(db) == before  # metadata consolidation: same input
    db.write(x[:10], y[:10], YEAR, {k: v[:10] for k, v in attrs.items()})
    assert input_revision(db) != before  # a new fragment


def test_input_revision_of_a_year_ignores_other_years_and_consolidation(tmp_path):
    """Ingesting 2023 into a zone array must not invalidate its 2024 products."""
    from alsdb.products._surfaces import input_revision

    db, x, y, attrs = _array(tmp_path, "years")
    before = input_revision(db, YEAR)
    assert before.startswith(f"year {YEAR}: ")
    db.write(x[:10], y[:10], YEAR - 1, {k: v[:10] for k, v in attrs.items()})  # another year
    assert input_revision(db, YEAR) == before
    db.consolidate(mode="fragments")  # same points, new fragments
    db.consolidate(mode="fragment_meta")
    assert input_revision(db, YEAR) == before
    db.write(x[:10], y[:10], YEAR, {k: v[:10] for k, v in attrs.items()})  # this year
    assert input_revision(db, YEAR) != before


def test_input_revision_of_a_year_follows_the_manifest(tmp_path):
    """Files ingested (or re-ingested) for a year change it; a new manifest entry is enough."""
    from alsdb.core.alsdatabase import _MANIFEST_PREFIX

    db, *_ = _array(tmp_path, "manifest")
    before = db.data_revision(YEAR)
    entry = {"year": YEAR - 1, "n_points": 5, "status": "ok", "ts": "t0"}
    db._write_metadata(f"{_MANIFEST_PREFIX}other_year.laz", json.dumps(entry))
    assert db.data_revision(YEAR) == before
    db._write_metadata(f"{_MANIFEST_PREFIX}this_year.laz", json.dumps({**entry, "year": YEAR}))
    after = db.data_revision(YEAR)
    assert after != before
    db._write_metadata(
        f"{_MANIFEST_PREFIX}this_year.laz", json.dumps({**entry, "year": YEAR, "ts": "t1"})
    )
    assert db.data_revision(YEAR) != after  # re-ingested


def test_input_revision_falls_back_to_the_fragments_when_the_array_records_nothing(tmp_path):
    """An array written without alsdb has neither manifest nor write revisions."""
    from alsdb.products._surfaces import input_revision

    db, x, y, attrs = _array(tmp_path, "foreign")
    assert db.data_revision(YEAR - 5) is None
    before = input_revision(db, YEAR - 5)
    assert before == input_revision(db)  # all fragments
    with tiledb.open(db.array_uri, mode="w") as arr:  # a write alsdb does not know about
        arr[(x[:3], y[:3], np.full(3, YEAR - 5, np.int16))] = _full_row(db, attrs, 3)
    assert input_revision(db, YEAR - 5) != before


def _full_row(db, attrs, n):
    with tiledb.open(db.array_uri) as arr:
        names = [arr.schema.attr(i) for i in range(arr.schema.nattr)]
    return {a.name: attrs[a.name][:n] if a.name in attrs else np.zeros(n, a.dtype) for a in names}


def test_a_worker_that_never_exits_does_not_block_the_pool_shutdown():
    """A job whose tiles were all written waited 2.5 h for one worker to exit."""
    import multiprocessing
    import multiprocessing.connection
    import time
    from concurrent.futures import ProcessPoolExecutor

    from alsdb.utils.parallel import _shutdown_pool

    pool = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))
    pool.submit(time.sleep, 3600)  # a worker stuck for an hour
    assert pool.submit(abs, -1).result() == 1  # the other one answers
    sentinels = [p.sentinel for p in pool._processes.values()]
    t0 = time.monotonic()
    _shutdown_pool(pool, grace=1.0)
    assert time.monotonic() - t0 < 30
    exited = multiprocessing.connection.wait(sentinels, timeout=10)  # the pool's thread reaps them
    assert len(exited) == len(sentinels) == 2


def test_every_s3_setting_is_a_tiledb_option_and_dead_requests_fail_within_a_minute():
    """Unknown keys are ignored silently: max_retries/backoff_* never had an effect."""
    from alsdb.providers.tiledb_provider import TileDBProvider

    known = {k for k, _ in tiledb.Config().items()}
    db = TileDBProvider(storage_type="s3", uri="s3://bucket/array", url="https://s3.example.org",
                        credentials={"AccessKeyId": "x", "SecretAccessKey": "y"})  # fmt: skip
    s3 = {k: v for k, v in db._raw_cfg.items() if k.startswith("vfs.s3.")}
    assert not set(s3) - known, sorted(set(s3) - known)
    assert int(s3["vfs.s3.request_timeout_ms"]) <= 60_000


def test_a_kept_reader_opens_the_array_once_and_recovers_from_a_failed_query(tmp_path, monkeypatch):
    """Each open re-reads every fragment's metadata (35 MB per tile on the national arrays)."""
    import pickle

    db, *_ = _array(tmp_path, "kept")
    expected = np.sort(query_to_array(db, BBOX, YEAR, attributes=("Z",))["Z"])
    opens = []
    real = tiledb.open
    monkeypatch.setattr(
        tiledb, "open", lambda *a, **k: opens.append(k.get("mode")) or real(*a, **k)
    )
    reader = db.with_config()
    reader.keep_reader_open()
    for _ in range(3):
        assert np.array_equal(
            np.sort(query_to_array(reader, BBOX, YEAR, attributes=("Z",))["Z"]), expected
        )
    assert opens == ["r"]  # one open for three tiles
    with pytest.raises(RuntimeError), reader.open("r"):
        raise RuntimeError("S3 dropped the read")  # a failed query drops the handle
    query_to_array(reader, BBOX, YEAR, attributes=("Z",))
    assert opens == ["r", "r"]
    # never shared with another process or a copy
    assert pickle.loads(pickle.dumps(reader)).__dict__.get("_reader") is None
    assert not reader.with_config().__dict__.get("_keep_reader")


def test_tile_workers_in_processes_give_the_same_products_as_threads(tmp_path):
    db, *_ = _array(tmp_path, "procs")
    common = {"resolution": 1.0, "bbox": BBOX, "year": YEAR, "tile_size": 250.0}
    out = {}
    for mode in ("threads", "processes"):
        store = ALSZarrStore(str(tmp_path / f"{mode}.zarr"))
        compute_dtm(db, store, **common, n_workers=2, parallel=mode)
        out[mode] = store.to_dataset(1.0)["dtm"].values
    assert np.isfinite(out["threads"]).any()
    assert np.array_equal(out["threads"], out["processes"], equal_nan=True)
