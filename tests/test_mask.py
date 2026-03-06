import numpy as np
import pytest

from stitchcrop import (
    generate_crop_mask,
    load_crop_mask,
    make_grid,
    save_crop_mask,
    stitch_cores,
)
from stitchcrop.stitch import CoreLocation


def make_locations():
    """2×2 grid of 10×8 cores."""
    H, W = 10, 8
    return {
        "a": CoreLocation(y_offset=0,  x_offset=0,  height=H, width=W),
        "b": CoreLocation(y_offset=0,  x_offset=W,  height=H, width=W),
        "c": CoreLocation(y_offset=H,  x_offset=0,  height=H, width=W),
        "d": CoreLocation(y_offset=H,  x_offset=W,  height=H, width=W),
    }


# ---------------------------------------------------------------------------
# generate_crop_mask
# ---------------------------------------------------------------------------


def test_mask_shape_and_dtype():
    locations = make_locations()
    mask, _ = generate_crop_mask((20, 16), locations)
    assert mask.shape == (20, 16)
    assert mask.dtype == np.uint16


def test_mask_id_assignment():
    locations = make_locations()
    mask, id_to_name = generate_crop_mask((20, 16), locations)

    # IDs are 1-based in iteration order
    for mask_id, name in id_to_name.items():
        assert mask_id >= 1
        loc = locations[name]
        region = mask[loc.y_offset : loc.y_offset + loc.height,
                      loc.x_offset : loc.x_offset + loc.width]
        assert np.all(region == mask_id), f"Region for {name} has wrong value"


def test_mask_id_to_name_covers_all_cores():
    locations = make_locations()
    _, id_to_name = generate_crop_mask((20, 16), locations)
    assert set(id_to_name.values()) == set(locations.keys())


def test_mask_background_is_zero():
    # Core smaller than cell → padding remains 0
    locations = {
        "a": CoreLocation(y_offset=0, x_offset=0, height=6, width=6),
    }
    mask, _ = generate_crop_mask((10, 10), locations)

    # Core region is 1
    assert np.all(mask[:6, :6] == 1)
    # Padding to the right
    assert np.all(mask[:6, 6:] == 0)
    # Padding below
    assert np.all(mask[6:, :] == 0)


def test_mask_no_overlap():
    locations = make_locations()
    mask, id_to_name = generate_crop_mask((20, 16), locations)
    # Every non-zero pixel should be exactly one of the IDs
    for mask_id in id_to_name:
        assert np.sum(mask == mask_id) == 10 * 8  # height * width


# ---------------------------------------------------------------------------
# save_crop_mask / load_crop_mask
# ---------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path):
    locations = make_locations()
    mask, id_to_name = generate_crop_mask((20, 16), locations)

    path = tmp_path / "mask.tiff"
    save_crop_mask(mask, id_to_name, path)
    loaded_mask, loaded_id_to_name = load_crop_mask(path)

    assert np.array_equal(mask, loaded_mask)
    assert loaded_id_to_name == id_to_name


def test_load_id_to_name_keys_are_int(tmp_path):
    locations = make_locations()
    mask, id_to_name = generate_crop_mask((20, 16), locations)
    path = tmp_path / "mask.tiff"
    save_crop_mask(mask, id_to_name, path)
    _, loaded = load_crop_mask(path)

    for key in loaded:
        assert isinstance(key, int)


def test_save_load_preserves_dtype(tmp_path):
    locations = make_locations()
    mask, id_to_name = generate_crop_mask((20, 16), locations)
    path = tmp_path / "mask.tiff"
    save_crop_mask(mask, id_to_name, path)
    loaded_mask, _ = load_crop_mask(path)
    assert loaded_mask.dtype == np.uint16
