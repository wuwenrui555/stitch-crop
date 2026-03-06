import numpy as np
import pytest

from stitchcrop import (
    crop_cores,
    generate_crop_mask,
    make_grid,
    stitch_cores,
)


def make_distinct_images(n, shape, dtype=np.uint16):
    """n images filled with distinct values 1..n."""
    return [np.full(shape, fill_value=i + 1, dtype=dtype) for i in range(n)]


# ---------------------------------------------------------------------------
# Round-trip: stitch → mask → crop
# ---------------------------------------------------------------------------


def test_roundtrip_multichannel():
    C, H, W = 3, 20, 16
    names = ["a", "b", "c", "d"]
    images = make_distinct_images(4, (C, H, W))
    grid = make_grid(names, ncol=2)

    stitched, locations = stitch_cores(images, names, grid)
    mask, id_to_name = generate_crop_mask(stitched.shape[-2:], locations)
    crops = crop_cores(stitched, mask, id_to_name)

    for i, name in enumerate(names):
        assert name in crops
        assert crops[name].shape == (C, H, W)
        assert np.all(crops[name] == i + 1), f"Round-trip mismatch for {name}"


def test_roundtrip_single_channel():
    H, W = 20, 16
    names = ["a", "b", "c", "d"]
    images = make_distinct_images(4, (H, W))
    grid = make_grid(names, ncol=2)

    stitched, locations = stitch_cores(images, names, grid)
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)
    crops = crop_cores(stitched, mask, id_to_name)

    for i, name in enumerate(names):
        assert crops[name].shape == (H, W)
        assert np.all(crops[name] == i + 1)


def test_roundtrip_unequal_sizes():
    # Cores of different sizes — crop should return each at its original size
    img_a = np.full((20, 16), fill_value=1, dtype=np.uint16)
    img_b = np.full((12, 10), fill_value=2, dtype=np.uint16)
    names = ["a", "b"]
    grid = make_grid(names, ncol=2)

    stitched, locations = stitch_cores([img_a, img_b], names, grid)
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)
    crops = crop_cores(stitched, mask, id_to_name)

    assert crops["a"].shape == (20, 16)
    assert crops["b"].shape == (12, 10)
    assert np.all(crops["a"] == 1)
    assert np.all(crops["b"] == 2)


# ---------------------------------------------------------------------------
# ndim and dtype preserved
# ---------------------------------------------------------------------------


def test_crop_preserves_ndim_multichannel():
    images = make_distinct_images(2, (3, 10, 10))
    names = ["a", "b"]
    stitched, locations = stitch_cores(images, names, make_grid(names))
    mask, id_to_name = generate_crop_mask(stitched.shape[-2:], locations)
    crops = crop_cores(stitched, mask, id_to_name)
    assert all(v.ndim == 3 for v in crops.values())


def test_crop_preserves_ndim_single():
    images = make_distinct_images(2, (10, 10))
    names = ["a", "b"]
    stitched, locations = stitch_cores(images, names, make_grid(names))
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)
    crops = crop_cores(stitched, mask, id_to_name)
    assert all(v.ndim == 2 for v in crops.values())


def test_crop_preserves_dtype():
    images = [np.full((10, 10), i + 1, dtype=np.uint8) for i in range(4)]
    names = ["a", "b", "c", "d"]
    stitched, locations = stitch_cores(images, names, make_grid(names, ncol=2))
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)
    crops = crop_cores(stitched, mask, id_to_name)
    assert all(v.dtype == np.uint8 for v in crops.values())


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_missing_id_silently_omitted():
    images = make_distinct_images(2, (10, 10))
    names = ["a", "b"]
    stitched, locations = stitch_cores(images, names, make_grid(names))
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)

    # Add a phantom ID that has no pixels in the mask
    id_to_name[99] = "phantom"
    crops = crop_cores(stitched, mask, id_to_name)

    assert "phantom" not in crops
    assert "a" in crops
    assert "b" in crops


def test_all_cores_returned():
    names = ["a", "b", "c", "d", "e", "f"]
    images = make_distinct_images(6, (10, 10))
    grid = make_grid(names, ncol=3)
    stitched, locations = stitch_cores(images, names, grid)
    mask, id_to_name = generate_crop_mask(stitched.shape, locations)
    crops = crop_cores(stitched, mask, id_to_name)
    assert set(crops.keys()) == set(names)
