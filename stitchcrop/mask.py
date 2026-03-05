import json
from pathlib import Path

import numpy as np
import tifffile

from .stitch import CoreLocation


def generate_crop_mask(
    stitched_shape: tuple[int, int],
    locations: dict[str, CoreLocation],
) -> tuple[np.ndarray, dict[int, str]]:
    """
    Generate a label mask for cropping cores back from a stitched image.

    Each core's exact pixel region (height x width, not padded) is filled
    with a unique integer ID. Background (padding) is 0.

    Parameters
    ----------
    stitched_shape : tuple[int, int]
        (H, W) of the stitched image.
    locations : dict[str, CoreLocation]
        Per-core location info from stitch_cores().

    Returns
    -------
    mask : np.ndarray
        (H, W) uint16 label image.
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name.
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
    """
    Save a crop mask as a TIFF with core ID mapping stored in the description.

    The description is a JSON string:
        {"id_to_name": {"1": "core_A", "2": "core_B", ...}}
    """
    metadata = {"id_to_name": {str(k): v for k, v in id_to_name.items()}}
    tifffile.imwrite(
        path,
        mask,
        metadata={"axes": "YX"},
        description=json.dumps(metadata),
    )


def load_crop_mask(path: Path) -> tuple[np.ndarray, dict[int, str]]:
    """
    Load a crop mask saved by save_crop_mask().

    Returns
    -------
    mask : np.ndarray
    id_to_name : dict[int, str]
    """
    mask = tifffile.imread(path)
    with tifffile.TiffFile(path) as tif:
        description = tif.pages[0].description
    metadata = json.loads(description)
    id_to_name = {int(k): v for k, v in metadata["id_to_name"].items()}
    return mask, id_to_name
