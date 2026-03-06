import json
from pathlib import Path

import numpy as np
import tifffile

from .stitch import CoreLocation


def generate_crop_mask(
    stitched_shape: tuple[int, int],
    locations: dict[str, CoreLocation],
) -> tuple[np.ndarray, dict[int, str]]:
    """Generate a label mask for cropping cores back from a stitched image.

    Each core's exact pixel region (``height × width``, not including padding)
    is filled with a unique positive integer ID. Background and padding cells
    are 0. The ID assignment follows the iteration order of ``locations``.

    Parameters
    ----------
    stitched_shape : tuple[int, int]
        ``(H, W)`` of the stitched image, i.e. ``stitched.shape[-2:]``.
    locations : dict[str, CoreLocation]
        Per-core location info returned by :func:`stitch_cores`.

    Returns
    -------
    mask : np.ndarray
        ``(H, W)`` uint16 label image. Value ``0`` is background; values
        ``1..N`` each correspond to one core.
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name. Suitable for passing
        directly to :func:`save_crop_mask` and :func:`crop_cores`.
    """
    mask = np.zeros(stitched_shape, dtype=np.uint16)
    id_to_name: dict[int, str] = {}

    for mask_id, (name, loc) in enumerate(locations.items(), start=1):
        id_to_name[mask_id] = name
        mask[
            loc.y_offset : loc.y_offset + loc.height,
            loc.x_offset : loc.x_offset + loc.width,
        ] = mask_id

    return mask, id_to_name


def save_crop_mask(
    mask: np.ndarray,
    id_to_name: dict[int, str],
    path: Path,
) -> None:
    """Save a crop mask as a TIFF with core ID mapping in the image description.

    The ``ImageDescription`` tag stores a JSON string of the form::

        {"id_to_name": {"1": "core_A", "2": "core_B", ...}}

    Parameters
    ----------
    mask : np.ndarray
        ``(H, W)`` uint16 label image from :func:`generate_crop_mask`.
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name.
    path : Path
        Destination file path. Parent directory must exist.
    """
    metadata = {"id_to_name": {str(k): v for k, v in id_to_name.items()}}
    tifffile.imwrite(
        path,
        mask,
        metadata={"axes": "YX"},
        description=json.dumps(metadata),
    )


def load_crop_mask(path: Path) -> tuple[np.ndarray, dict[int, str]]:
    """Load a crop mask previously saved by :func:`save_crop_mask`.

    Parameters
    ----------
    path : Path
        Path to the TIFF file written by :func:`save_crop_mask`.

    Returns
    -------
    mask : np.ndarray
        ``(H, W)`` uint16 label image.
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name.
    """
    mask = tifffile.imread(path)
    with tifffile.TiffFile(path) as tif:
        description = tif.pages[0].description
    metadata = json.loads(description)
    id_to_name = {int(k): v for k, v in metadata["id_to_name"].items()}
    return mask, id_to_name
