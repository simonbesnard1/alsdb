# SPDX-License-Identifier: EUPL-1.2
"""X/Y stored as scaled integers (xy_scale): exact for LAS grids, refused off the grid."""

import numpy as np
import pytest
import tiledb

from alsdb.core.alsdatabase import ALSDatabase
from alsdb.products._tiling import query_to_array
from alsdb.utils.schema import TileDBSchemaConfig, create_schema, scale_grids

DOMAIN = {"domain_min_x": 300_000.0, "domain_max_x": 320_000.0,
          "domain_min_y": 4_680_000.0, "domain_max_y": 4_700_000.0}  # fmt: skip
YEAR = 2021


def _db(tmp_path, name="a", **cfg):
    db = ALSDatabase(storage_type="local", uri=str(tmp_path / name),
                     schema_cfg=TileDBSchemaConfig(**DOMAIN, **cfg))  # fmt: skip
    db.create(crs="EPSG:25830")
    return db


def _las_points(n, scale, offset, rng):
    """Coordinates as a LAS file stores them: integers times the scale plus the offset."""
    ix = rng.integers(0, 1_000_000, n)
    iy = rng.integers(0, 1_000_000, n)
    return ix * scale + offset[0], iy * scale + offset[1], rng.integers(100_000, 200_000, n) * scale


def test_xy_scale_stores_the_coordinates_as_scaled_integers():
    plain = create_schema(TileDBSchemaConfig(**DOMAIN))
    scaled = create_schema(TileDBSchemaConfig(**DOMAIN, xy_scale=0.001, z_scale=0.001))
    assert scale_grids(plain) == {}
    assert scale_grids(scaled) == {
        "X": (0.001, 300_000.0),
        "Y": (0.001, 4_680_000.0),
        "Z": (0.001, 0.0),
    }


def test_xy_scale_refuses_a_domain_wider_than_32_bit_steps():
    with pytest.raises(ValueError, match="32-bit"):  # the default global domain: 4e10 mm
        create_schema(TileDBSchemaConfig(xy_scale=0.001))
    create_schema(TileDBSchemaConfig(xy_scale=0.001, **DOMAIN))  # 2e7 mm: fits


@pytest.mark.parametrize("offset", [(300_000.0, 4_680_000.0), (308_000.0, 4_688_394.45)])
def test_las_coordinates_come_back_exactly(tmp_path, offset):
    """Equal offsets: bit-identical. Offsets whole steps apart (PNOA 2021 CYL): float noise only."""
    x, y, z = _las_points(20_000, 0.001, offset, np.random.default_rng(0))
    db = _db(tmp_path, xy_scale=0.001, z_scale=0.001)
    db.write(x, y, YEAR, {"Z": z})
    pts = query_to_array(
        db, (300_000.0, 4_680_000.0, 320_000.0, 4_700_000.0), YEAR, attributes=("Z",)
    )
    order_in, order_out = np.lexsort((z, y, x)), np.lexsort((pts["Z"], pts["Y"], pts["X"]))
    dx = np.abs(pts["X"][order_out] - x[order_in]).max()
    dy = np.abs(pts["Y"][order_out] - y[order_in]).max()
    assert len(pts) == len(x)
    if offset == (300_000.0, 4_680_000.0):
        assert dx == 0.0 and dy == 0.0
    else:
        assert dx < 1e-8 and dy < 1e-8  # a few units in the last place, far below the 1 mm step


@pytest.mark.parametrize("field", ["X", "Z"])
def test_values_off_the_grid_are_refused_not_rounded(tmp_path, field):
    x, y, z = _las_points(1_000, 0.001, (300_000.0, 4_680_000.0), np.random.default_rng(1))
    if field == "X":
        x = x + 0.0004  # a 0.1 mm file scale: would be rounded by 0.4 mm
    else:
        z = z + 0.0004
    db = _db(tmp_path, xy_scale=0.001, z_scale=0.001)
    with pytest.raises(ValueError, match=f"{field}: 1000 values are not whole steps"):
        db.write(x, y, YEAR, {"Z": z})
    assert len(tiledb.array_fragments(db.array_uri)) == 0  # nothing written


def test_without_scales_any_coordinate_is_stored(tmp_path):
    db = _db(tmp_path)
    x, y = np.array([300_000.12345678]), np.array([4_680_000.98765432])
    db.write(x, y, YEAR, {"Z": np.array([100.123456])})
    pts = query_to_array(
        db, (300_000.0, 4_680_000.0, 300_001.0, 4_680_001.0), YEAR, attributes=("Z",)
    )
    assert pts["X"][0] == x[0] and pts["Y"][0] == y[0]
