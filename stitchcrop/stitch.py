from dataclasses import dataclass

import numpy as np


@dataclass
class CoreLocation:
    y_offset: int
    x_offset: int
    height: int
    width: int


def stitch_cores(
    images: list[np.ndarray],
    names: list[str],
    grid: list[list[str | None]],
) -> tuple[np.ndarray, dict[str, CoreLocation]]:
    """
    Stitch core images into a single large image according to a grid layout.

    Images are placed at grid positions based on global max height/width
    (all cells are the same size; smaller images are zero-padded).

    Parameters
    ----------
    images : list[np.ndarray]
        Image arrays, each (C, H, W) or (H, W). All must have the same ndim.
    names : list[str]
        Core IDs, same order as images.
    grid : list[list[str | None]]
        2D layout from make_grid(). None entries are empty cells.

    Returns
    -------
    stitched : np.ndarray
        Combined image: (C, nrow*max_h, ncol*max_w) or (nrow*max_h, ncol*max_w).
    locations : dict[str, CoreLocation]
        Per-core offset and original size in the stitched image.
    """
    if len(images) != len(names):
        raise ValueError("images and names must have the same length")
    if not images:
        raise ValueError("images cannot be empty")

    ndims = {img.ndim for img in images}
    if len(ndims) > 1:
        raise ValueError(f"All images must have the same ndim, got {ndims}")
    is_multichannel = images[0].ndim == 3

    if is_multichannel:
        n_channels = {img.shape[0] for img in images}
        if len(n_channels) > 1:
            raise ValueError(f"All images must have the same number of channels, got {n_channels}")
        n_channel = images[0].shape[0]
        heights = [img.shape[1] for img in images]
        widths = [img.shape[2] for img in images]
    else:
        n_channel = 1
        heights = [img.shape[0] for img in images]
        widths = [img.shape[1] for img in images]

    max_height = max(heights)
    max_width = max(widths)

    n_rows = len(grid)
    max_cols = max(len(row) for row in grid)

    if is_multichannel:
        stitched = np.zeros(
            (n_channel, n_rows * max_height, max_cols * max_width),
            dtype=images[0].dtype,
        )
    else:
        stitched = np.zeros(
            (n_rows * max_height, max_cols * max_width),
            dtype=images[0].dtype,
        )

    name_to_img = dict(zip(names, images))
    name_to_size = {
        name: (heights[i], widths[i]) for i, name in enumerate(names)
    }

    locations: dict[str, CoreLocation] = {}

    for row_idx, row in enumerate(grid):
        for col_idx, name in enumerate(row):
            if name is None:
                continue

            img = name_to_img[name]
            h, w = name_to_size[name]
            y_offset = row_idx * max_height
            x_offset = col_idx * max_width

            if is_multichannel:
                stitched[:, y_offset : y_offset + h, x_offset : x_offset + w] = img
            else:
                stitched[y_offset : y_offset + h, x_offset : x_offset + w] = img

            locations[name] = CoreLocation(
                y_offset=y_offset,
                x_offset=x_offset,
                height=h,
                width=w,
            )

    return stitched, locations
