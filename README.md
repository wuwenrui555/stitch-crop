# stitchcrop

Stitch TMA core images into a grid for batch processing, then crop them back to individual cores.

## Background

Many image analysis tools (cell segmentation, phenotyping, etc.) run more efficiently on larger images than on many small ones. `stitchcrop` addresses this by:

1. Arranging individual core images into a grid (stitch)
2. Running your analysis on the stitched image
3. Recovering per-core results using a self-describing label mask (crop)

The label mask is saved as an OME-TIFF with its integer-ID → core-name mapping stored in the `ImageDescription` tag, so the file carries everything needed to reverse the operation.

## Installation

```bash
pip install git+https://github.com/wuwenrui555/stitch-crop.git
```

```bash
uv add git+https://github.com/wuwenrui555/stitch-crop.git
```

## Workflow

```
┌──────────────────────────────────────────────────────────────┐
│  core_1.ome.tiff                                             │
│  core_2.ome.tiff  ──► make_grid() ──► stitch_cores()         │
│  ...                                       │                 │
│  core_N.ome.tiff                           ▼                 │
│                                    stitched.ome.tiff         │
│                                            │                 │
│                               generate_crop_mask()           │
│                               save_crop_mask()               │
│                                            │                 │
│                                    crop_mask.tiff            │
│                                    (self-describing)         │
│                                            │                 │
│                         [your analysis on stitched image]    │
│                                            │                 │
│                               load_crop_mask()               │
│                               crop_cores()                   │
│                                            │                 │
│                               per-core results               │
└──────────────────────────────────────────────────────────────┘
```

## Usage

### Step 1 — Plan the grid layout

`make_grid` arranges core IDs into a 2D layout used by `stitch_cores`.

```python
from stitchcrop import make_grid

names = ["core_1", "core_2", "core_3", "core_4", "core_5"]

# Auto: near-square layout  →  [["core_1", "core_2", "core_3"], ["core_4", "core_5"]]
grid = make_grid(names)

# Fixed columns
grid = make_grid(names, ncol=4)

# Fixed rows
grid = make_grid(names, nrow=2)

# Fully custom — rows can have different lengths; use None for empty cells
grid = make_grid(
    names,
    layout=[
        ["core_1", "core_2", "core_3"],
        ["core_4", "core_5", None],
    ],
)
```

### Step 2 — Stitch

`stitch_cores` places each core into a shared canvas. All cells are sized to
the global maximum height and width; smaller cores are zero-padded.

```python
from stitchcrop import stitch_cores
from pyratiff import TiffZarrReader

names  = ["core_1", "core_2", "core_3", "core_4"]
images = [np.asarray(TiffZarrReader.from_ometiff(f"core_{i}.ome.tiff").zimg) for i in range(1, 5)]
grid   = make_grid(names, ncol=2)

stitched, locations = stitch_cores(images, names, grid)
# stitched: np.ndarray  (C, H, W)
# locations: {"core_1": CoreLocation(y_offset, x_offset, height, width), ...}
```

`locations` also gives you coordinate offsets for transforming per-core
annotations into stitched-image space:

```python
stitched_x = per_core_x + locations["core_1"].x_offset
stitched_y = per_core_y + locations["core_1"].y_offset
```

### Step 3 — Generate and save the crop mask

The mask is a `uint16` label image: value `0` is background, value `i` marks
the pixel region of the `i`-th core. The integer-to-name mapping is embedded
in the TIFF's `ImageDescription` tag as JSON, making the file self-contained.

```python
from stitchcrop import generate_crop_mask, save_crop_mask
from pathlib import Path

mask, id_to_name = generate_crop_mask(stitched.shape[-2:], locations)
save_crop_mask(mask, id_to_name, Path("crop_mask.tiff"))
```

### Step 4 — Crop back

After processing the stitched image (segmentation, channel quantification, etc.),
load the crop mask and recover individual cores.

```python
from stitchcrop import load_crop_mask, crop_cores

mask, id_to_name = load_crop_mask(Path("crop_mask.tiff"))
crops = crop_cores(processed_stitched, mask, id_to_name)
# crops["core_1"] → np.ndarray  (C, H, W)
```

Bounding boxes are derived from the mask pixels rather than from stored
coordinates, which avoids off-by-one ambiguity when the mask is the
authoritative source of truth.

### Reading and writing OME-TIFF

`TiffZarrReader` and `PyramidWriter` are re-exported from
[`pyratiff`](https://github.com/wuwenrui555/pyratiff) for convenience.

```python
from stitchcrop import TiffZarrReader, PyramidWriter

# Read (lazy, zarr-backed)
reader = TiffZarrReader.from_ometiff("image.ome.tiff")
print(reader.channel_names)
img = reader.zimg[:]                            # load full array (C, H, W)
ch  = reader.zimg_dict["DAPI"][:512, :512]     # single channel, region

# Write pyramidal OME-TIFF
writer = PyramidWriter.from_array(array, channel_names=reader.channel_names)
writer.export_ometiff_pyramid("output.ome.tiff")
```

## API reference

### `make_grid`

```python
make_grid(names, *, layout=None, ncol=None, nrow=None) -> list[list[str | None]]
```

| Parameter | Type | Description |
|---|---|---|
| `names` | `list[str]` | Core IDs to arrange |
| `layout` | `list[list[str \| None]]` | Fully custom 2D arrangement; `None` for empty cells |
| `ncol` | `int` | Number of columns |
| `nrow` | `int` | Number of rows; derives `ncol = ceil(n / nrow)` |

Priority: `layout` > `ncol` > `nrow` > auto near-square.

---

### `stitch_cores`

```python
stitch_cores(images, names, grid) -> tuple[np.ndarray, dict[str, CoreLocation]]
```

| Parameter | Type | Description |
|---|---|---|
| `images` | `list[np.ndarray]` | `(C, H, W)` or `(H, W)` arrays, same order as `names` |
| `names` | `list[str]` | Core IDs |
| `grid` | `list[list[str \| None]]` | Layout from `make_grid` |

Returns `(stitched, locations)`. All images must have the same `ndim` and the
same number of channels.

---

### `CoreLocation`

Dataclass attached to each core in `locations`.

| Field | Type | Description |
|---|---|---|
| `y_offset` | `int` | Top edge in the stitched image (pixels) |
| `x_offset` | `int` | Left edge in the stitched image (pixels) |
| `height` | `int` | Original core height |
| `width` | `int` | Original core width |

---

### `generate_crop_mask`

```python
generate_crop_mask(stitched_shape, locations) -> tuple[np.ndarray, dict[int, str]]
```

Returns `(mask, id_to_name)`. `mask` is `uint16`; value `0` is background,
values `1..N` each correspond to one core in the iteration order of `locations`.

---

### `save_crop_mask` / `load_crop_mask`

```python
save_crop_mask(mask, id_to_name, path)
load_crop_mask(path) -> tuple[np.ndarray, dict[int, str]]
```

The TIFF `ImageDescription` tag stores:

```json
{"id_to_name": {"1": "core_1", "2": "core_2", ...}}
```

---

### `crop_cores`

```python
crop_cores(stitched, mask, id_to_name) -> dict[str, np.ndarray]
```

Returns `{core_name: array}` with the same dtype and `ndim` as `stitched`.
Cores whose ID has no pixels in `mask` are silently omitted.

---

### `TiffZarrReader` / `PyramidWriter`

Re-exported from [`pyratiff`](https://github.com/wuwenrui555/pyratiff).
See that package's documentation for full details.
