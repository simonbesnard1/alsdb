# SPDX-License-Identifier: EUPL-1.2
"""Ingest of large collections: stray points, equivalent CRS, domain, crash recovery, processes."""

import json
import os
import struct

import numpy as np
import pytest

from alsdb.core.alsdatabase import ALSDatabase, _fragment_stamps, _ingest_workers
from alsdb.tile.tile import Tile
from alsdb.utils.parallel import RetryingProcessPool
from alsdb.utils.schema import TileDBSchemaConfig

N = 5000


def _write_las(path, srs=None, strays=0, seed=0):
    """A LAS file of N points in a 50 m square; *strays* extra points far outside it.

    The header bounds are then set to the square, as in the PNOA files whose
    header is right and a few point records are corrupt.
    """
    import pdal

    rng = np.random.default_rng(seed)
    n = N + strays
    pts = np.zeros(n, dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("Classification", "u1")])
    pts["X"], pts["Y"] = 500_000 + rng.uniform(0, 50, n), 4_600_000 + rng.uniform(0, 50, n)
    pts["Z"] = 100 + rng.uniform(0, 20, n)
    pts["Classification"] = 2
    pts["X"][N:] = -2_000_000  # corrupt records (RIB_A01_2014_laz_7: X/Y of +-21,000 km)
    writer = {"type": "writers.las", "filename": str(path), "scale_x": 0.01, "scale_y": 0.01,
              "scale_z": 0.01, "offset_x": 0, "offset_y": 0, "offset_z": 0}  # fmt: skip
    if srs:
        writer["a_srs"] = srs
    pdal.Pipeline(json.dumps([writer]), arrays=[pts]).execute()
    if strays:  # header bounds of the good points (LAS 1.x header: max/min X, Y, Z from byte 179)
        good = pts[:N]
        values = []
        for dim in ("X", "Y", "Z"):
            values += [good[dim].max(), good[dim].min()]
        with open(path, "r+b") as f:
            f.seek(179)
            f.write(struct.pack("<6d", *values))
    return path


def _db(tmp_path, crs="EPSG:25830", schema_cfg=None, name="db"):
    db = ALSDatabase(storage_type="local", uri=str(tmp_path / name), schema_cfg=schema_cfg)
    db.create(crs=crs)
    return db


def _points(db):
    with db.open("r") as arr:
        return arr[:]


def test_points_outside_the_header_are_dropped_before_storage(tmp_path):
    las = _write_las(tmp_path / "SITE_2017_a.las", strays=3)
    tile = Tile(las)
    data = next(tile.read())
    assert len(data) == N and tile.dropped_outside_header == 3
    db = _db(tmp_path)
    assert db.ingest_many([las]) == {las.name: N}
    entry = db.load_manifest()[las.name]
    assert entry["dropped_outside_header"] == 3
    assert entry["bbox"][0] >= 500_000  # the stored extent, not the corrupt one
    assert _points(db)["X"].min() >= 500_000


def test_a_header_that_misses_many_points_fails_instead_of_dropping_them(tmp_path):
    las = _write_las(tmp_path / "SITE_2017_a.las", strays=50)  # 1%: the header is wrong
    db = _db(tmp_path)
    assert db.ingest_many([las]) == {las.name: 0}
    entry = db.load_manifest()[las.name]
    assert entry["status"] == "failed" and "header is probably wrong" in entry["error"]


def test_a_crs_with_the_same_coordinates_is_accepted(tmp_path):
    # PNOA: EPSG:3042 (ETRS89 / UTM 30N, N-E axis order) in files of a 25830 zone
    las = _write_las(tmp_path / "SITE_2017_a.las", srs="EPSG:3042")
    db = _db(tmp_path, crs="EPSG:25830")
    assert db.ingest_many([las]) == {las.name: N}
    assert db.load_manifest()[las.name]["crs"] == "EPSG:25830"
    other = _write_las(tmp_path / "SITE_2017_b.las", srs="EPSG:25831")  # another zone: rejected
    assert db.ingest_many([other]) == {other.name: 0}
    assert "CRS mismatch" in db.load_manifest()[other.name]["error"]


def test_a_file_outside_the_domain_fails_before_it_is_read(tmp_path):
    cfg = TileDBSchemaConfig(domain_min_x=0, domain_max_x=400_000,
                             domain_min_y=4_000_000, domain_max_y=5_000_000)  # fmt: skip
    db = _db(tmp_path, schema_cfg=cfg)
    las = _write_las(tmp_path / "SITE_2017_a.las")
    assert db.ingest_many([las]) == {las.name: 0}
    error = db.load_manifest()[las.name]["error"]
    assert "outside the array's X domain" in error and "TileDBSchemaConfig" in error


def _interrupt(db, name, stamp):
    """Leave *name* as a write interrupted after (or before) its fragment at *stamp*."""
    entry = {"status": "writing", "fragment_timestamp": stamp, "ts": "x"}
    db._write_metadata("ingestion_manifest/" + name, json.dumps(entry))


def test_an_interrupted_write_is_removed_and_the_file_ingested_once(tmp_path):
    files = [_write_las(tmp_path / f"SITE_2017_{i}.las", seed=i) for i in range(2)]
    db = _db(tmp_path)
    db.ingest_many(files)
    stamp = db.load_manifest()[files[1].name]["fragment_timestamp"]
    assert stamp in {s[0] for s in _fragment_stamps(_list_fragments(db))}
    _interrupt(db, files[1].name, stamp)  # killed after the commit, before the entry
    assert db.ingest_many(files) == {files[0].name: 0, files[1].name: N}
    assert len(_points(db)["X"]) == 2 * N and db.fragment_count() == 2
    assert db.load_manifest()[files[1].name]["status"] == "ok"
    third = _write_las(tmp_path / "SITE_2017_2.las", seed=2)
    _interrupt(db, third.name, 1)  # killed before its fragment was written
    assert db.ingest_many([*files, third])[third.name] == N
    assert len(_points(db)["X"]) == 3 * N


def test_an_interrupted_write_sharing_its_timestamp_is_left_alone(tmp_path):
    files = [_write_las(tmp_path / f"SITE_2017_{i}.las", seed=i) for i in range(2)]
    db = _db(tmp_path)
    db.ingest_many(files[:1])
    stamp = db.load_manifest()[files[0].name]["fragment_timestamp"]
    _interrupt(db, files[1].name, stamp)  # same timestamp as a recorded file
    assert db.ingest_many(files) == {files[0].name: 0, files[1].name: 0}
    assert db.load_manifest()[files[1].name]["status"] == "writing"
    assert len(_points(db)["X"]) == N  # the recorded file's fragment is kept
    with pytest.raises(ValueError, match="cannot be removed alone"):
        db.ingest(files[1])


def _list_fragments(db):
    import tiledb

    return tiledb.VFS(ctx=db.ctx).ls(db.array_uri + "/__fragments")


def test_processes_and_staging_store_the_same_points_as_threads(tmp_path):
    files = [_write_las(tmp_path / f"SITE_2017_{i}.las", seed=i) for i in range(4)]
    stage = tmp_path / "stage"
    threads = _db(tmp_path, name="threads")
    threads.ingest_many(files, n_workers=2)
    procs = _db(tmp_path, name="procs")
    out = procs.ingest_many(files, n_workers=2, parallel="processes", stage_dir=stage)
    assert out == {f.name: N for f in files}
    assert set(procs.load_manifest()) == {f.name for f in files}  # original names, not the copies
    assert not any(stage.iterdir())  # copies deleted
    a, b = _points(threads), _points(procs)
    for data in (a, b):
        order = np.lexsort((data["Z"], data["Y"], data["X"]))
        for k in data:
            data[k] = data[k][order]
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_ingest_workers_fit_the_largest_file(tmp_path):
    small, large = tmp_path / "s.laz", tmp_path / "l.laz"
    small.write_bytes(b"0" * 1000)
    large.write_bytes(b"")
    os.truncate(large, 100_000_000)  # 100 MB: ~4.8 GB to ingest
    assert _ingest_workers(24, [small], budget=64e9) == 24
    assert _ingest_workers(24, [small, large], budget=64e9) == 12
    assert _ingest_workers(1, [large], budget=1e9) == 1


def _die_on_two(item):
    if item == 2:
        os._exit(137)
    return item * 10


def test_pool_can_give_up_on_one_item_and_go_on():
    with RetryingProcessPool(2) as pool:
        out = {}
        for item, future in pool.map_unordered(_die_on_two, range(5), give_up=True):
            out[item] = future.exception() or future.result()
    assert [out[i] for i in (0, 1, 3, 4)] == [0, 10, 30, 40]
    assert isinstance(out[2], RuntimeError) and "even alone" in str(out[2])
