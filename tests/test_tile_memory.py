# SPDX-License-Identifier: EUPL-1.2
"""Workers sized to memory, and tiles retried with fewer workers when a worker process dies."""

import logging
import os
from pathlib import Path

import numpy as np
import pytest

from alsdb.products._tiling import memory_budget, run_tiled, tile_points, workers_for_memory

TILES = [((i, 0.0, i + 1.0, 1.0), (i, 0.0, i + 1.0, 1.0)) for i in range(6)]


def _dying_worker(provider, query_bbox, crop_bbox, store, tile_index, *, folder, always):
    """Kill this worker process on tile 2 (once, or every time), as the OOM killer would."""
    folder = Path(folder)
    if tile_index == 2 and (always or not (folder / "died").exists()):
        (folder / "died").touch()
        os._exit(137)
    (folder / f"tile_{tile_index}").touch()


def test_tiles_of_a_dead_worker_are_retried_with_fewer_workers(provider, store, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="alsdb.utils.parallel"):
        run_tiled(_dying_worker, provider, TILES, store, 2, parallel="processes",
                  folder=str(tmp_path), always=False)  # fmt: skip
    assert sorted(p.name for p in tmp_path.glob("tile_*")) == [f"tile_{i}" for i in range(6)]
    assert "retrying" in caplog.text and "with 1 workers" in caplog.text


def test_a_tile_that_kills_its_worker_even_alone_raises(provider, store, tmp_path):
    with pytest.raises(RuntimeError, match="died on tile 2 even alone"):
        run_tiled(_dying_worker, provider, TILES, store, 2, parallel="processes",
                  folder=str(tmp_path), always=True)  # fmt: skip


def test_workers_fit_the_memory_of_the_largest_tile():
    # The H31 2023 case: tiles of ~18 M points, 55,000 fragments, 64 GB, 20 workers asked.
    assert workers_for_memory(20, 18e6, fragments=55_000, budget=64e9) == 14
    assert workers_for_memory(20, 18e6, fragments=55_000, processes=False, budget=64e9) == 17
    assert workers_for_memory(8, 1e6, fragments=1_000, budget=64e9) == 8  # light tiles: as asked
    assert workers_for_memory(8, 1e9, budget=1e9) == 1  # never fewer than one
    assert 0 < memory_budget() < float("inf")


def test_tile_points_spread_each_file_over_its_extent():
    manifest = {
        "a": {"status": "ok", "year": 2023, "n_points": 1000, "bbox": [0, 0, 100, 100]},
        "b": {"status": "ok", "year": 2023, "n_points": 400, "bbox": [50, 0, 150, 100]},
        "c": {"status": "ok", "year": 2024, "n_points": 9999, "bbox": [0, 0, 100, 100]},
    }
    est = tile_points(manifest, [(0, 0, 50, 100), (50, 0, 100, 100), (200, 0, 300, 100)], 2023)
    np.testing.assert_allclose(est, [500, 700, 0])
