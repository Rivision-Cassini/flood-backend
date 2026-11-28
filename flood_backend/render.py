"""Depth rasters -> transparent PNG overlays in WGS84 for web maps (Leaflet imageOverlay, MapLibre image
source). The image covers `bounds` = [[south, west], [north, east]]; dry cells are transparent."""
from __future__ import annotations

import io

import numpy as np


class Overlay:
    """Reprojection from a model grid to WGS84, computed once and reused for every frame."""

    def __init__(self, transform, crs, shape):
        from rasterio.warp import calculate_default_transform
        ny, nx = shape
        left, top = transform.c, transform.f
        right, bottom = left + nx * transform.a, top + ny * transform.e
        self.src = (transform, crs)
        self.dst_transform, self.width, self.height = calculate_default_transform(
            crs, "EPSG:4326", nx, ny, left=left, bottom=bottom, right=right, top=top)
        t = self.dst_transform
        self.bounds = [[t.f + self.height * t.e, t.c], [t.f, t.c + self.width * t.a]]   # [[S, W], [N, E]]

    def warp(self, arr):
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
        out = np.full((self.height, self.width), np.nan, np.float32)
        reproject(np.asarray(arr, np.float32), out, src_transform=self.src[0], src_crs=self.src[1], src_nodata=np.nan,
                  dst_transform=self.dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
                  resampling=Resampling.nearest)
        return out

    def png(self, arr, vmin=0.0, vmax=5.0, threshold=0.05, cmap="Blues", path=None):
        """Colour a raster (e.g. depth in m) and return PNG bytes (or write to path)."""
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import colormaps
        a = self.warp(arr)
        rgba = colormaps[cmap](np.clip((np.nan_to_num(a, nan=0) - vmin) / (vmax - vmin), 0, 1) * 0.75 + 0.25)
        rgba[..., 3] = np.where(np.isfinite(a) & (a > threshold), 0.85, 0.0)
        img = (rgba * 255).astype(np.uint8)
        import matplotlib.image as mpimg
        buf = io.BytesIO()
        mpimg.imsave(buf, img, format="png")
        data = buf.getvalue()
        if path:
            with open(path, "wb") as f:
                f.write(data)
        return data
