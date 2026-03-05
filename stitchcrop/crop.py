import numpy as np


def crop_cores(
    stitched: np.ndarray,
    mask: np.ndarray,
    id_to_name: dict[int, str],
) -> dict[str, np.ndarray]:
    """
    Crop individual cores back from a stitched image using a label mask.

    The bounding box of each core is derived from the mask (pixels where
    mask == id), so the crop is authoritative and avoids off-by-one issues.

    Parameters
    ----------
    stitched : np.ndarray
        Stitched image: (C, H, W) or (H, W).
    mask : np.ndarray
        (H, W) label image from generate_crop_mask() / load_crop_mask().
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name.

    Returns
    -------
    dict[str, np.ndarray]
        {core_name: cropped_array}, same dtype and ndim as stitched.
    """
    result: dict[str, np.ndarray] = {}

    for mask_id, name in id_to_name.items():
        rows, cols = np.where(mask == mask_id)
        if rows.size == 0:
            continue
        y_min, y_max = int(rows.min()), int(rows.max()) + 1
        x_min, x_max = int(cols.min()), int(cols.max()) + 1

        if stitched.ndim == 3:
            result[name] = stitched[:, y_min:y_max, x_min:x_max]
        else:
            result[name] = stitched[y_min:y_max, x_min:x_max]

    return result
