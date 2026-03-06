from dataclasses import dataclass

import numpy as np


@dataclass
class CoreLocation:
    """Position and size of a core in the stitched image.

    Attributes
    ----------
    y_offset : int
        Top edge of the core in the stitched image (pixels).
    x_offset : int
        Left edge of the core in the stitched image (pixels).
    height : int
        Original height of the core (pixels). May be less than the cell
        height when the global max height is larger.
    width : int
        Original width of the core (pixels). May be less than the cell
        width when the global max width is larger.

    Notes
    -----
    To transform a per-core coordinate ``(x, y)`` to stitched-image
    coordinates, add the corresponding offsets::

        stitched_x = x + loc.x_offset
        stitched_y = y + loc.y_offset
    """

    y_offset: int
    x_offset: int
    height: int
    width: int


def stitch_cores(
    images: list[np.ndarray],
    names: list[str],
    grid: list[list[str | None]],
) -> tuple[np.ndarray, dict[str, CoreLocation]]:
    """Stitch core images into a single large image according to a grid layout.

    All grid cells share a global maximum height and width. Cores smaller than
    the maximum are zero-padded on the right and bottom edges.

    Parameters
    ----------
    images : list[np.ndarray]
        Image arrays to stitch. Each must be ``(C, H, W)`` for multi-channel
        or ``(H, W)`` for single-channel. All images must have the same
        ``ndim`` and the same number of channels (when multi-channel).
    names : list[str]
        Core IDs corresponding to each image in ``images``. Must be the same
        length as ``images``.
    grid : list[list[str | None]]
        2D layout produced by :func:`make_grid`. ``None`` entries are treated
        as empty (padded) cells.

    Returns
    -------
    stitched : np.ndarray
        Combined image with shape
        ``(C, n_rows * max_h, max_cols * max_w)`` for multi-channel input, or
        ``(n_rows * max_h, max_cols * max_w)`` for single-channel input.
        Dtype matches the input images.
    locations : dict[str, CoreLocation]
        Mapping from core name to its :class:`CoreLocation` in the stitched
        image. Use ``loc.x_offset`` / ``loc.y_offset`` to transform per-core
        coordinates to stitched-image coordinates.

    Raises
    ------
    ValueError
        When ``images`` and ``names`` have different lengths, when ``images``
        is empty, when images have mixed ``ndim``, or when multi-channel images
        have different channel counts.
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
