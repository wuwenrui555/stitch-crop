import concurrent.futures
import itertools
import json
import multiprocessing
import os
import pathlib
import re
import uuid
from pathlib import Path
from typing import Union
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import skimage.transform
import tifffile
import zarr
from tqdm import tqdm

TQDM_FORMAT = "{desc}: {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"


class TiffZarrReader:
    """Lazy TIFF reader backed by zarr, with channel-name indexing.

    Supports OME-TIFF and QPTIFF formats via the ``from_ometiff`` and
    ``from_qptiff`` class methods. Direct construction accepts any TIFF
    with manually supplied channel names.

    Attributes
    ----------
    zimg : zarr.Array
        Full image array, shape ``(C, H, W)`` or ``(H, W)``.
    channel_names : list[str]
        Channel names in the same order as the first axis of ``zimg``.
    zimg_dict : dict[str, zarr.Array]
        Per-channel lazy arrays keyed by channel name, each shape ``(H, W)``.
    """

    def __init__(
        self,
        tiff_f: Union[str, pathlib.Path],
        channel_names: list[str] = None,
    ):
        """
        Parameters
        ----------
        tiff_f : str or pathlib.Path
            Path to the TIFF file.
        channel_names : list[str], optional
            Names of the channels. Defaults to ``["channel_0", ...]`` when
            ``None``.

        Raises
        ------
        FileNotFoundError
            When ``tiff_f`` does not exist.
        ValueError
            When the image has unsupported dimensions, or when the length of
            ``channel_names`` does not match the number of channels.
        """
        tiff_f = pathlib.Path(tiff_f)
        if not tiff_f.exists():
            raise FileNotFoundError(f"File not found: {tiff_f}")

        self.zimg = zarr.open(tifffile.imread(tiff_f, level=0, aszarr=True), mode="r")

        if self.zimg.ndim == 3:
            if channel_names is None:
                channel_names = [f"channel_{i}" for i in range(self.zimg.shape[0])]
            n_channel = self.zimg.shape[0]
        elif self.zimg.ndim == 2:
            if channel_names is None:
                channel_names = ["channel_0"]
            n_channel = 1
        else:
            raise ValueError(f"Unsupported number of dimensions: {self.zimg.ndim}")
        if len(channel_names) != n_channel:
            raise ValueError(
                f"channel_names: Expected {n_channel} channel names, got {len(channel_names)}"
            )
        self.channel_names = channel_names

        self.zimg_dict = {
            channel_name: zarr.open(
                tifffile.imread(tiff_f, key=i, level=0, aszarr=True), mode="r"
            )
            for i, channel_name in enumerate(self.channel_names)
        }

    @classmethod
    def from_ometiff(
        cls,
        tiff_f: Union[str, pathlib.Path],
        markerlist_f: Union[str, pathlib.Path] = None,
    ) -> "TiffZarrReader":
        """Initialize a :class:`TiffZarrReader` from an OME-TIFF file.

        Channel names are read from the OME-XML metadata embedded in the file,
        or from a plain-text marker list when ``markerlist_f`` is provided.

        Parameters
        ----------
        tiff_f : str or pathlib.Path
            Path to the ``.ome.tiff`` file.
        markerlist_f : str or pathlib.Path, optional
            Path to a plain-text file with one channel name per line.
            When provided, overrides the names extracted from OME-XML.

        Returns
        -------
        TiffZarrReader
        """
        if markerlist_f is None:
            channel_names = cls.extract_channel_names_ometiff(tiff_f)
        else:
            with open(markerlist_f) as f:
                channel_names = [x.strip() for x in f.readlines()]
        return cls(tiff_f, channel_names)

    @classmethod
    def from_qptiff(
        cls,
        tiff_f: Union[str, pathlib.Path],
        markerlist_f: Union[str, pathlib.Path] = None,
    ) -> "TiffZarrReader":
        """Initialize a :class:`TiffZarrReader` from a QPTIFF file.

        Channel names are parsed from the ``ScanProfile`` JSON embedded in
        the ``ImageDescription`` tag, or from a plain-text marker list when
        ``markerlist_f`` is provided.

        Parameters
        ----------
        tiff_f : str or pathlib.Path
            Path to the ``.qptiff`` file.
        markerlist_f : str or pathlib.Path, optional
            Path to a plain-text file with one channel name per line.
            When provided, overrides the names parsed from the file.

        Returns
        -------
        TiffZarrReader
        """
        if markerlist_f is None:
            channel_names = cls.extract_channel_names_qptiff(tiff_f)
        else:
            with open(markerlist_f) as f:
                channel_names = [x.strip() for x in f.readlines()]
        return cls(tiff_f, channel_names)

    @staticmethod
    def extract_channel_names_ometiff(path: Union[str, pathlib.Path]) -> list[str]:
        """Extract channel names from an OME-TIFF file."""
        with tifffile.TiffFile(path) as tif:
            ome_metadata = ElementTree.fromstring(tif.ome_metadata)
            ome_channels = ome_metadata.findall(".//{*}Channel")
            metadata = pd.DataFrame([channel.attrib for channel in ome_channels])
            if "Name" in metadata.columns:
                channel_names = metadata["Name"].tolist()
            else:
                channel_names = [f"Channel {i}" for i in range(len(metadata))]
        return channel_names

    @staticmethod
    def extract_channel_names_qptiff(path: Union[str, pathlib.Path]) -> list[str]:
        """Extract channel names from a QPTIFF file."""
        with tifffile.TiffFile(path) as im:
            xml_string = im.series[0].pages[0].tags["ImageDescription"].value
            scan_profile = ElementTree.fromstring(xml_string).find(".//ScanProfile")
            if scan_profile is None:
                raise ValueError(
                    "ScanProfile element not found in the provided XML string."
                )
            scan_profile_data = json.loads(scan_profile.text)
            wells = scan_profile_data.get("experimentDescription").get("wells")
            qptiff_metadata = pd.concat(
                [
                    pd.DataFrame(well.get("items")).assign(
                        wellName=well.get("wellName")
                    )
                    for well in wells
                ],
                ignore_index=True,
            )
            is_marker = (qptiff_metadata["markerName"] != "--") & (
                qptiff_metadata["id"].apply(
                    lambda x: re.search(r"^0+(-0+)+$", x.strip()) is None
                )
            )
            channel_names = (
                qptiff_metadata.loc[is_marker]
                .drop_duplicates(["id", "markerName"])["markerName"]
                .tolist()
            )
        return channel_names

    def channel_index(self, channels: Union[str, list[str]]) -> Union[int, list[int]]:
        """Return the index (or indices) of one or more channels by name.

        Parameters
        ----------
        channels : str or list[str]
            A single channel name or a list of channel names.

        Returns
        -------
        int or list[int]
            Index of the channel in ``self.channel_names``, or a list of
            indices when ``channels`` is a list.

        Raises
        ------
        ValueError
            When ``channel_names`` is ``None`` or ``channels`` has an
            unsupported type.
        """
        if self.channel_names is None:
            raise ValueError("Channel names not found")
        if isinstance(channels, str):
            return self.channel_names.index(channels)
        elif isinstance(channels, list):
            return [self.channel_names.index(ch) for ch in channels]
        else:
            raise ValueError(f"Invalid channel type: {type(channels)}")

    def slice_array(self, ymin: int, ymax: int, xmin: int, xmax: int) -> zarr.Array:
        """Slice a zarr array."""
        return self.zimg[ymin:ymax, xmin:xmax]

    def slice_dict(
        self, ymin: int, ymax: int, xmin: int, xmax: int
    ) -> dict[str, zarr.Array]:
        """Slice a dictionary of zarr arrays."""
        return {
            channel_name: self.zimg_dict[channel_name][ymin:ymax, xmin:xmax]
            for channel_name in self.channel_names
        }


class PyramidWriter:
    def __init__(
        self,
        in_imgs: list[np.ndarray | zarr.Array],
        in_chns: list[str],
        target_shape: tuple[int, int],
        target_dtype: np.dtype,
    ):
        self.in_imgs = [np.asarray(img).astype(target_dtype) for img in in_imgs]
        self.in_chns = in_chns
        self.target_shape = target_shape
        self.target_dtype = target_dtype

    @classmethod
    def from_fs(
        cls,
        input_data: list[Union[str, pathlib.Path]],
        channel_names: list[str] = None,
        is_mask: bool = False,
    ) -> "PyramidWriter":
        """
        Process file paths input format.

        Parameters
        ----------
        input_data : list[Union[str, pathlib.Path]]
            A list of file paths to TIFF images.
        channel_names : list[str], optional
            Names of the channels.
        is_mask : bool, optional
            Whether the images are masks.
        """
        if channel_names is None:
            channel_names = [f"channel_{i}" for i in range(len(input_data))]
        if len(channel_names) != len(input_data):
            raise ValueError(
                f"channel_names: Expected {len(input_data)} channel names, got {len(channel_names)}"
            )

        in_imgs = []
        in_chns = []
        for i, path in tqdm(
            enumerate(input_data),
            total=len(input_data),
            desc="Loading images",
            bar_format=TQDM_FORMAT,
        ):
            channel_name = channel_names[i]
            img_in = zarr.open(tifffile.imread(path, level=0, aszarr=True), mode="r")
            if i == 0:
                target_shape = img_in.shape[-2:]

            if img_in.ndim == 2:
                PyramidWriter._validate_image_2d(
                    shape=img_in.shape,
                    dtype=img_in.dtype,
                    target_shape=target_shape,
                    is_mask=is_mask,
                    msg_tag=channel_name,
                )
                in_imgs.append(np.asarray(img_in))
                in_chns.append(channel_name)
            elif img_in.ndim == 3:
                for j in range(img_in.shape[0]):
                    img = np.asarray(img_in[j])
                    PyramidWriter._validate_image_2d(
                        shape=img.shape,
                        dtype=img.dtype,
                        target_shape=target_shape,
                        is_mask=is_mask,
                        msg_tag=f"{channel_name}_{j}",
                    )
                    in_imgs.append(img)
                    in_chns.append(f"{channel_name}_{j}")
            else:
                raise ValueError(f"{path}: Unsupported dimensions: {img_in.ndim}")

        target_dtype = max([img.dtype for img in in_imgs])
        return cls(in_imgs, in_chns, target_shape, target_dtype)

    @classmethod
    def from_array(
        cls,
        input_data: Union[np.ndarray, zarr.Array],
        channel_names: list[str] = None,
        is_mask: bool = False,
    ) -> "PyramidWriter":
        """
        Process array input format (2D or 3D).

        Parameters
        ----------
        input_data : Union[np.ndarray, zarr.Array]
            2D (treated as single channel) or 3D (C, H, W) array.
        channel_names : list[str], optional
            Names of the channels.
        is_mask : bool, optional
            Whether the images are masks.
        """
        if input_data.ndim == 2:
            input_data = input_data[np.newaxis, ...]
        elif input_data.ndim != 3:
            raise ValueError(
                f"input_data: Expected 2D or 3D array, got shape {input_data.shape}"
            )

        if channel_names is None:
            channel_names = [f"channel_{i}" for i in range(input_data.shape[0])]
        if len(channel_names) != input_data.shape[0]:
            raise ValueError(
                f"channel_names: Expected {input_data.shape[0]} channel names, got {len(channel_names)}"
            )

        target_shape = input_data.shape[-2:]
        in_imgs = []
        in_chns = []
        for channel_name, img in zip(channel_names, input_data):
            img = np.asarray(img)
            PyramidWriter._validate_image_2d(
                shape=img.shape,
                dtype=img.dtype,
                target_shape=target_shape,
                is_mask=is_mask,
                msg_tag=channel_name,
            )
            in_imgs.append(img)
            in_chns.append(channel_name)

        target_dtype = max([img.dtype for img in in_imgs])
        return cls(in_imgs, in_chns, target_shape, target_dtype)

    @classmethod
    def from_dict(
        cls,
        input_data: dict[str, Union[np.ndarray, zarr.Array]],
        channel_names: list[str] = None,
        is_mask: bool = False,
    ) -> "PyramidWriter":
        """
        Process dictionary input format.

        Parameters
        ----------
        input_data : dict[str, Union[np.ndarray, zarr.Array]]
            Keys are channel names, values are 2D or 3D arrays.
        channel_names : list[str], optional
            Names of the channels. If None, uses dictionary keys.
        is_mask : bool, optional
            Whether the images are masks.
        """
        if channel_names is None:
            channel_names = list(input_data.keys())
        if len(channel_names) != len(input_data):
            raise ValueError(
                f"channel_names: Expected {len(input_data)} channel names, got {len(channel_names)}"
            )

        target_shape = next(iter(input_data.values())).shape[-2:]
        in_imgs = []
        in_chns = []
        for channel_name, img_in in zip(channel_names, input_data.values()):
            if not isinstance(img_in, (np.ndarray, zarr.Array)):
                raise ValueError(f"{channel_name}: Unsupported type: {type(img_in)}")
            if img_in.ndim == 2:
                img_in = np.asarray(img_in)
                PyramidWriter._validate_image_2d(
                    shape=img_in.shape,
                    dtype=img_in.dtype,
                    target_shape=target_shape,
                    is_mask=is_mask,
                    msg_tag=channel_name,
                )
                in_imgs.append(img_in)
                in_chns.append(channel_name)
            elif img_in.ndim == 3:
                for i in range(img_in.shape[0]):
                    img = np.asarray(img_in[i])
                    PyramidWriter._validate_image_2d(
                        shape=img.shape,
                        dtype=img.dtype,
                        target_shape=target_shape,
                        is_mask=is_mask,
                        msg_tag=f"{channel_name}_{i}",
                    )
                    in_imgs.append(img)
                    in_chns.append(f"{channel_name}_{i}")
            else:
                raise ValueError(
                    f"{channel_name}: Unsupported dimensions: {img_in.ndim}"
                )

        target_dtype = max([img.dtype for img in in_imgs])
        return cls(in_imgs, in_chns, target_shape, target_dtype)

    @staticmethod
    def _validate_image_2d(
        shape: tuple[int, int],
        dtype: np.dtype,
        target_shape: tuple[int, int],
        is_mask: bool = False,
        msg_tag: str = None,
    ):
        prefix = f"{msg_tag}: " if msg_tag is not None else ""
        if dtype in (np.uint32, np.int32):
            if not is_mask:
                raise ValueError(
                    f"{prefix}32-bit images are only supported with is_mask=True"
                )
        elif dtype not in (np.uint8, np.uint16):
            raise ValueError(f"{prefix}Unsupported dtype: {dtype}")
        if shape != target_shape:
            raise ValueError(
                f"{prefix}Shape mismatch: expected {target_shape}, got {shape}"
            )

    @staticmethod
    def _create_metadata(pixel_size: float, channel_names: list[str]) -> dict:
        metadata = {"UUID": uuid.uuid4().urn}
        if pixel_size:
            metadata.update(
                {
                    "PhysicalSizeX": pixel_size,
                    "PhysicalSizeXUnit": "µm",
                    "PhysicalSizeY": pixel_size,
                    "PhysicalSizeYUnit": "µm",
                }
            )
        if channel_names:
            metadata.update({"Channel": {"Name": channel_names}})
        return metadata

    @staticmethod
    def _create_tile_generators(
        in_imgs: list[zarr.Array],
        output_f: pathlib.Path,
        num_channels: int,
        tile_size: int,
        is_mask: bool,
        target_dtype: np.dtype,
        target_shape: tuple[int, int],
        num_threads: int,
    ) -> tuple:
        num_levels = max(1, int(np.ceil(np.log2(max(target_shape) / tile_size)) + 1))
        factors = 2 ** np.arange(num_levels)
        shapes = np.ceil(np.array(target_shape) / factors[:, None]).astype(int)
        cshapes = np.ceil(shapes / tile_size).astype(int)

        pool = concurrent.futures.ThreadPoolExecutor(num_threads)

        def tiles0():
            ts = tile_size
            ch, cw = cshapes[0]
            for zimg in in_imgs:
                img = zimg[:]
                for j in range(ch):
                    for i in range(cw):
                        yield img[ts * j : ts * (j + 1), ts * i : ts * (i + 1)]
                del img

        def tiles(level):
            with tifffile.TiffFile(output_f, is_ome=False) as tiff_out:
                zimg = zarr.open(tiff_out.series[0].aszarr(level=level - 1))
                ts = tile_size * 2

            def tile(coords):
                c, j, i = coords
                if zimg.ndim == 2:
                    assert c == 0
                    t = zimg[ts * j : ts * (j + 1), ts * i : ts * (i + 1)]
                else:
                    t = zimg[c, ts * j : ts * (j + 1), ts * i : ts * (i + 1)]
                if is_mask:
                    return t[::2, ::2]
                return np.round(
                    skimage.transform.downscale_local_mean(t, (2, 2))
                ).astype(target_dtype)

            ch, cw = cshapes[level]
            coords = itertools.product(range(num_channels), range(ch), range(cw))
            yield from pool.map(tile, coords)

        return tiles0, tiles, num_levels, shapes, cshapes

    def export_ometiff_pyramid(
        self,
        output_f: Union[str, pathlib.Path],
        pixel_size: float = None,
        tile_size: int = 256,
        is_mask: bool = False,
        num_threads: int = 8,
        overwrite: bool = True,
    ):
        """
        Assemble a pyramidal OME-TIFF file.

        Parameters
        ----------
        output_f : Union[str, pathlib.Path]
            Path to the output OME-TIFF file.
        pixel_size : float, optional
            Pixel size in microns.
        tile_size : int, optional
            Width of pyramid tiles (must be a multiple of 16). Default 256.
        is_mask : bool, optional
            Use nearest-neighbor downsampling for masks. Default False.
        num_threads : int, optional
            Number of parallel threads. Default 8.
        overwrite : bool, optional
            Overwrite existing file. Default True.
        """
        output_f = pathlib.Path(output_f)
        if output_f.exists():
            if overwrite:
                print(f"Overwriting existing file: {output_f}")
                output_f.unlink()
            else:
                raise FileExistsError(f"Output file already exists: {output_f}")

        if num_threads == 0:
            if hasattr(os, "sched_getaffinity"):
                num_threads = len(os.sched_getaffinity(0))
            else:
                num_threads = multiprocessing.cpu_count()
            print(f"Using {num_threads} worker threads")
        tifffile.TIFF.MAXWORKERS = num_threads
        tifffile.TIFF.MAXIOWORKERS = num_threads * 5

        metadata = PyramidWriter._create_metadata(
            pixel_size=pixel_size,
            channel_names=self.in_chns,
        )
        num_channels = len(self.in_chns)

        tiles0, tiles, num_levels, shapes, cshapes = PyramidWriter._create_tile_generators(
            in_imgs=self.in_imgs,
            output_f=output_f,
            num_channels=num_channels,
            tile_size=tile_size,
            is_mask=is_mask,
            target_dtype=self.target_dtype,
            target_shape=self.target_shape,
            num_threads=num_threads,
        )

        pbar = tqdm(
            total=sum(cs[0] * cs[1] for cs in cshapes),
            desc="Writing tiles",
            bar_format=TQDM_FORMAT,
        )
        with tifffile.TiffWriter(output_f, ome=True, bigtiff=True) as writer:
            for level, shape in enumerate(shapes):
                if level == 0:
                    writer.write(
                        data=tiles0(),
                        shape=(num_channels,) + tuple(shape),
                        subifds=num_levels - 1,
                        dtype=self.target_dtype,
                        tile=(tile_size, tile_size),
                        compression="adobe_deflate",
                        predictor=True,
                        metadata=metadata,
                    )
                else:
                    writer.write(
                        data=tiles(level),
                        shape=(num_channels,) + tuple(shape),
                        subfiletype=1,
                        dtype=self.target_dtype,
                        tile=(tile_size, tile_size),
                        compression="adobe_deflate",
                        predictor=True,
                    )
                pbar.update(cshapes[level][0] * cshapes[level][1])
        pbar.close()
