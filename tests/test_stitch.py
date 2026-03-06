import numpy as np
import pytest

from stitchcrop import CoreLocation, make_grid, stitch_cores


def make_images(shapes, dtype=np.uint16):
    """Create distinct test images (filled with their index+1)."""
    return [np.full(shape, fill_value=i + 1, dtype=dtype) for i, shape in enumerate(shapes)]


# ---------------------------------------------------------------------------
# Shape and dtype
# ---------------------------------------------------------------------------


def test_multichannel_shape():
    images = make_images([(3, 40, 60)] * 4)
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    stitched, _ = stitch_cores(images, names, grid)
    assert stitched.shape == (3, 80, 120)
    assert stitched.dtype == np.uint16


def test_single_channel_shape():
    images = make_images([(40, 60)] * 4)
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    stitched, _ = stitch_cores(images, names, grid)
    assert stitched.shape == (80, 120)


def test_dtype_preserved():
    images = [np.zeros((2, 10, 10), dtype=np.uint8) for _ in range(4)]
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    stitched, _ = stitch_cores(images, names, grid)
    assert stitched.dtype == np.uint8


# ---------------------------------------------------------------------------
# Pixel placement
# ---------------------------------------------------------------------------


def test_pixel_placement_multichannel():
    # 2×2 grid, each core 2×10×8, fill value = index+1
    C, H, W = 2, 10, 8
    images = make_images([(C, H, W)] * 4)
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    stitched, locations = stitch_cores(images, names, grid)

    for i, name in enumerate(names):
        loc = locations[name]
        region = stitched[:, loc.y_offset : loc.y_offset + H, loc.x_offset : loc.x_offset + W]
        assert np.all(region == i + 1), f"Wrong values for {name}"


def test_pixel_placement_single_channel():
    H, W = 10, 8
    images = make_images([(H, W)] * 4)
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    stitched, locations = stitch_cores(images, names, grid)

    for i, name in enumerate(names):
        loc = locations[name]
        region = stitched[loc.y_offset : loc.y_offset + H, loc.x_offset : loc.x_offset + W]
        assert np.all(region == i + 1)


# ---------------------------------------------------------------------------
# CoreLocation values
# ---------------------------------------------------------------------------


def test_corelocation_values():
    H, W = 10, 8
    images = make_images([(H, W)] * 4)
    names = ["a", "b", "c", "d"]
    grid = make_grid(names, ncol=2)
    _, locations = stitch_cores(images, names, grid)

    assert locations["a"] == CoreLocation(y_offset=0,  x_offset=0,  height=H, width=W)
    assert locations["b"] == CoreLocation(y_offset=0,  x_offset=W,  height=H, width=W)
    assert locations["c"] == CoreLocation(y_offset=H,  x_offset=0,  height=H, width=W)
    assert locations["d"] == CoreLocation(y_offset=H,  x_offset=W,  height=H, width=W)


# ---------------------------------------------------------------------------
# Padding (global max size)
# ---------------------------------------------------------------------------


def test_padding_zeros():
    # Two images: 10×10 and 6×6. Cell size = 10×10. Small image padded with 0.
    img_large = np.full((10, 10), fill_value=1, dtype=np.uint16)
    img_small = np.full((6, 6),   fill_value=2, dtype=np.uint16)
    names = ["big", "small"]
    grid = make_grid(names, ncol=2)
    stitched, locations = stitch_cores([img_large, img_small], names, grid)

    assert stitched.shape == (10, 20)

    # Small image content
    loc = locations["small"]
    assert np.all(stitched[loc.y_offset : loc.y_offset + 6, loc.x_offset : loc.x_offset + 6] == 2)

    # Padding area to the right of small image should be 0
    assert np.all(stitched[loc.y_offset : loc.y_offset + 6, loc.x_offset + 6 : loc.x_offset + 10] == 0)
    # Padding area below small image should be 0
    assert np.all(stitched[loc.y_offset + 6 : loc.y_offset + 10, loc.x_offset : loc.x_offset + 10] == 0)


def test_padding_location_records_original_size():
    img_large = np.zeros((10, 10), dtype=np.uint16)
    img_small = np.zeros((6, 6),   dtype=np.uint16)
    _, locations = stitch_cores(
        [img_large, img_small],
        ["big", "small"],
        make_grid(["big", "small"], ncol=2),
    )
    assert locations["small"].height == 6
    assert locations["small"].width == 6


# ---------------------------------------------------------------------------
# None cells in grid
# ---------------------------------------------------------------------------


def test_none_cell_is_zero():
    images = make_images([(10, 10)] * 3)
    names = ["a", "b", "c"]
    grid = [["a", "b"], ["c", None]]
    stitched, locations = stitch_cores(images, names, grid)

    # Bottom-right cell (None) should be all zeros
    assert np.all(stitched[10:, 10:] == 0)
    assert "None" not in locations
    assert len(locations) == 3


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_empty_images_raises():
    with pytest.raises(ValueError, match="cannot be empty"):
        stitch_cores([], [], [[]])


def test_mismatched_lengths_raises():
    images = make_images([(10, 10)] * 3)
    with pytest.raises(ValueError, match="same length"):
        stitch_cores(images, ["a", "b"], make_grid(["a", "b"]))


def test_mixed_ndim_raises():
    images = [np.zeros((3, 10, 10)), np.zeros((10, 10))]
    with pytest.raises(ValueError, match="same ndim"):
        stitch_cores(images, ["a", "b"], make_grid(["a", "b"]))


def test_mismatched_channels_raises():
    images = [np.zeros((3, 10, 10)), np.zeros((4, 10, 10))]
    with pytest.raises(ValueError, match="same number of channels"):
        stitch_cores(images, ["a", "b"], make_grid(["a", "b"]))
