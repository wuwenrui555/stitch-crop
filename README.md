# stitchcrop

A Python package for stitching TMA core images into a grid and cropping them back.

## Installation

```bash
pip install git+https://github.com/wuwenrui555/stitch-crop.git
```

Or with uv:

```bash
uv add git+https://github.com/wuwenrui555/stitch-crop.git
```

## Overview

The typical workflow is:

1. **Grid** — arrange core IDs into a 2D layout
2. **Stitch** — combine core images into one large image
3. **Mask** — generate a label mask that records each core's position
4. **Crop** — use the mask to recover individual cores from any processed stitched image

```
cores → make_grid → stitch_cores → [process stitched image]
                         ↓
               generate_crop_mask → save_crop_mask
                         ↓
               load_crop_mask → crop_cores → individual cores
```

## Usage

### 1. Grid layout

```python
from stitchcrop import make_grid

names = ["core_1", "core_2", "core_3", "core_4", "core_5"]

# Auto near-square
grid = make_grid(names)

# Fixed number of columns
grid = make_grid(names, ncol=4)

# Fixed number of rows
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

### 2. Stitch

```python
from stitchcrop import stitch_cores
import numpy as np

# images: list of (C, H, W) or (H, W) arrays, same order as names
images = [...]  # e.g. loaded with TiffZarrReader
names  = [...]

stitched, locations = stitch_cores(images, names, grid)

# locations["core_1"].y_offset / x_offset  — top-left corner in stitched image
# locations["core_1"].height / width        — original core size
```

`locations` can be used to transform per-core coordinates to stitched-image
coordinates:

```python
stitched_x = per_core_x + locations["core_1"].x_offset
stitched_y = per_core_y + locations["core_1"].y_offset
```

### 3. Generate and save the crop mask

```python
from stitchcrop import generate_crop_mask, save_crop_mask
from pathlib import Path

mask, id_to_name = generate_crop_mask(stitched.shape[-2:], locations)
save_crop_mask(mask, id_to_name, Path("crop_mask.tiff"))
```

The mask is a ``uint16`` label image where each pixel's value identifies its
core (``0`` = background / padding). The mapping is stored as JSON in the
TIFF's ``ImageDescription`` tag so the file is self-contained.

### 4. Crop back to individual cores

```python
from stitchcrop import load_crop_mask, crop_cores

mask, id_to_name = load_crop_mask(Path("crop_mask.tiff"))
crops = crop_cores(stitched, mask, id_to_name)
# crops["core_1"] → np.ndarray (C, H, W)
```

### Reading and writing OME-TIFF

```python
from stitchcrop import TiffZarrReader, PyramidWriter

# Read
reader = TiffZarrReader.from_ometiff("image.ome.tiff")
print(reader.channel_names)
img = reader.zimg[:]                              # load all channels
ch  = reader.zimg_dict["DAPI"][:100, :100]       # load a region, one channel

# Write pyramidal OME-TIFF
writer = PyramidWriter.from_array(array, channel_names=reader.channel_names)
writer.export_ometiff_pyramid("output.ome.tiff")
```

## API reference

| Function / Class | Module | Description |
|---|---|---|
| `make_grid` | `grid` | Arrange core names into a 2D layout |
| `stitch_cores` | `stitch` | Stitch images into a grid |
| `CoreLocation` | `stitch` | Dataclass holding a core's position and size |
| `generate_crop_mask` | `mask` | Create a label mask from stitch locations |
| `save_crop_mask` | `mask` | Save mask + metadata as TIFF |
| `load_crop_mask` | `mask` | Load mask + metadata from TIFF |
| `crop_cores` | `crop` | Crop individual cores from a stitched image |
| `TiffZarrReader` | `tiff` | Lazy TIFF reader with channel-name indexing |
| `PyramidWriter` | `tiff` | Pyramidal OME-TIFF writer |
