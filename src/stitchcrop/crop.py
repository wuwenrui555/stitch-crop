import numpy as np


def crop_cores(
    stitched: np.ndarray,
    mask: np.ndarray,
    id_to_name: dict[int, str],
) -> dict[str, np.ndarray]:
    """Crop individual cores back from a stitched image using a label mask.

    The bounding box for each core is derived directly from the mask
    (all pixels where ``mask == id``), which avoids off-by-one ambiguity.

    Parameters
    ----------
    stitched : np.ndarray
        Stitched image with shape ``(C, H, W)`` or ``(H, W)``.
    mask : np.ndarray
        ``(H, W)`` uint16 label image from :func:`generate_crop_mask` or
        :func:`load_crop_mask`.
    id_to_name : dict[int, str]
        Mapping from integer mask ID to core name, as returned by
        :func:`generate_crop_mask` or :func:`load_crop_mask`.

    Returns
    -------
    dict[str, np.ndarray]
        ``{core_name: cropped_array}`` with the same dtype and ``ndim`` as
        ``stitched``. Cores whose mask ID has no pixels in ``mask`` are
        silently omitted.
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
