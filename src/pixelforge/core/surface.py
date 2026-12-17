"""Deterministic numpy-backed indexed framebuffer and pixel art primitives."""

from __future__ import annotations

import itertools
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from pixelforge.core.surface_maps import MirrorSource, MirrorYSource, SurfaceMaps
from pixelforge.core.types import TRANSPARENT_INDEX, LightingAngle

DitherPattern = Literal["bayer2", "bayer4", "checker"]
DitherMask = Literal["all", "opaque"]
RegionSpec = Literal["all", "last"]
EdgeDirection = Literal["top", "bottom", "left", "right", "top_left"]


class Select:
    """Symbolic region selectors for post-draw surface operations."""

    ALL: Final[RegionSpec] = "all"
    LAST: Final[RegionSpec] = "last"


_BAYER_2X2: Final[NDArray[np.float64]] = (np.array([[0, 2], [3, 1]], dtype=np.float64) + 0.5) / 4.0
_BAYER_4X4: Final[NDArray[np.float64]] = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float64,
    )
    + 0.5
) / 16.0


def compute_dither_thresholds(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    pattern: DitherPattern = "bayer4",
) -> NDArray[np.float64]:
    """Return ordered dither thresholds in `[0, 1)` over `[x0, x1) x [y0, y1)`."""
    yy, xx = np.mgrid[y0:y1, x0:x1]
    if pattern == "bayer2":
        return np.asarray(_BAYER_2X2[yy & 1, xx & 1], dtype=np.float64)
    if pattern == "bayer4":
        return np.asarray(_BAYER_4X4[yy & 3, xx & 3], dtype=np.float64)
    if pattern == "checker":
        return np.where(((xx + yy) & 1) == 0, 0.25, 0.75)
    msg = f"Unsupported dither pattern: {pattern!r}"
    raise ValueError(msg)


def compute_dither_selection(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    pattern: DitherPattern = "bayer4",
    ratio: float = 0.5,
) -> NDArray[np.bool_]:
    """Compute a boolean mask selecting pixels for `color_b` over `[x0, x1) x [y0, y1)`."""
    if pattern == "checker":
        yy, xx = np.mgrid[y0:y1, x0:x1]
        if ratio <= 0.0:
            return np.zeros_like(xx, dtype=bool)
        if ratio >= 1.0:
            return np.ones_like(xx, dtype=bool)
        return np.asarray(((xx + yy) & 1) == 0, dtype=bool)
    thresholds = compute_dither_thresholds(x0, y0, x1, y1, pattern=pattern)
    return np.asarray(thresholds < ratio, dtype=bool)


def _normalize_index(color: int) -> int:
    idx = int(color)
    if idx < 0 or idx > TRANSPARENT_INDEX:
        msg = f"Palette index {color} out of range [0..{TRANSPARENT_INDEX}]"
        raise ValueError(msg)
    return idx


def only_colors_mask(patch: NDArray[np.uint8], only_colors: Sequence[int]) -> NDArray[np.bool_]:
    """Return a boolean mask matching pixels in `patch` whose index is in `only_colors`."""
    indices = np.array([_normalize_index(col) for col in only_colors], dtype=np.uint8)
    return np.asarray(np.isin(patch, indices), dtype=bool)


def apply_dither_region(
    surface: IndexedSurface,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color_a: int | None,
    color_b: int | None,
    *,
    pattern: DitherPattern = "bayer4",
    ratio: float = 0.5,
    mask: DitherMask = "all",
    only_colors: Sequence[int] | None = None,
    base_mask: NDArray[np.bool_] | None = None,
) -> None:
    """Apply ordered dithering over `[x0, x1) x [y0, y1)` with optional mask filters."""
    ca = _normalize_index(color_a) if color_a is not None else None
    cb = _normalize_index(color_b) if color_b is not None else None
    patch = surface.data[y0:y1, x0:x1]
    active = base_mask.copy() if base_mask is not None else np.ones_like(patch, dtype=bool)
    if mask == "opaque":
        active &= patch != TRANSPARENT_INDEX
    if only_colors is not None:
        active &= only_colors_mask(patch, only_colors)

    select_b = compute_dither_selection(x0, y0, x1, y1, pattern=pattern, ratio=ratio)
    maps = surface.maps
    if cb is not None:
        mask_b = active & select_b
        patch[mask_b] = cb
        if maps is not None:
            maps.write_region_mask(x0, y0, x1, y1, mask_b, erase=(cb == TRANSPARENT_INDEX))
    if ca is not None:
        mask_a = active & ~select_b
        patch[mask_a] = ca
        if maps is not None:
            maps.write_region_mask(x0, y0, x1, y1, mask_a, erase=(ca == TRANSPARENT_INDEX))


def _round_point(point: tuple[int | float, int | float]) -> tuple[int, int]:
    return (round(point[0]), round(point[1]))


class IndexedSurface:
    """Deterministic integer-grid indexed framebuffer backed by `numpy.ndarray(uint8)`."""

    width: int
    height: int
    data: NDArray[np.uint8]
    _maps: SurfaceMaps | None
    _last_bounds: tuple[int, int, int, int] | None
    _last_patch: NDArray[np.bool_] | None
    _capture_depth: int
    _capture_mask: NDArray[np.bool_] | None

    def __init__(
        self,
        width: int,
        height: int,
        initial_data: NDArray[np.uint8] | None = None,
        *,
        track_maps: bool = False,
        initial_maps: SurfaceMaps | None = None,
    ) -> None:
        w = int(width)
        h = int(height)
        if w <= 0 or h <= 0:
            msg = f"Surface dimensions must be positive, got {width}x{height}"
            raise ValueError(msg)

        self.width = w
        self.height = h
        if initial_data is not None:
            if initial_data.shape != (h, w):
                msg = f"Expected shape ({h}, {w}) for {w}x{h} surface, got {initial_data.shape}"
                raise ValueError(msg)
            self.data = np.array(initial_data, dtype=np.uint8, copy=True)
        else:
            self.data = np.full((h, w), TRANSPARENT_INDEX, dtype=np.uint8)

        if initial_maps is not None:
            self._maps = initial_maps.clone()
        elif track_maps:
            self._maps = SurfaceMaps(w, h)
        else:
            self._maps = None
        self._last_bounds = None
        self._last_patch = None
        self._capture_depth = 0
        self._capture_mask = None

    @property
    def last_bounds(self) -> tuple[int, int, int, int] | None:
        """Bounding box `(x, y, w, h)` of the last modified region, or `None`."""
        return self._last_bounds

    @property
    def last_mask(self) -> NDArray[np.bool_] | None:
        """Full `(height, width)` boolean mask of the last modified region, or `None`."""
        if self._last_bounds is None:
            return None
        bx, by, bw, bh = self._last_bounds
        mask = np.zeros((self.height, self.width), dtype=bool)
        if self._last_patch is None:
            mask[by : by + bh, bx : bx + bw] = True
        else:
            mask[by : by + bh, bx : bx + bw] = self._last_patch
        return mask

    @contextmanager
    def capture_last_op(self) -> Generator[None]:
        """Group nested pixel writes into a single `last_bounds` / `last_mask` region."""
        if self._capture_depth == 0:
            self._capture_mask = np.zeros((self.height, self.width), dtype=bool)
        self._capture_depth += 1
        try:
            yield
        finally:
            self._capture_depth -= 1
            if self._capture_depth == 0 and self._capture_mask is not None:
                self._set_last_from_full_mask(self._capture_mask)
                self._capture_mask = None

    def _set_last_from_full_mask(self, full_mask: NDArray[np.bool_]) -> None:
        ys, xs = np.nonzero(full_mask)
        if len(xs) == 0:
            return
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        self._last_bounds = (x0, y0, x1 - x0, y1 - y0)
        self._last_patch = full_mask[y0:y1, x0:x1].copy()

    def _record_last_rect(self, x0: int, y0: int, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            return
        if self._capture_depth > 0 and self._capture_mask is not None:
            self._capture_mask[y0 : y0 + h, x0 : x0 + w] = True
            return
        self._last_bounds = (x0, y0, w, h)
        self._last_patch = None

    def _record_last_patch(self, x0: int, y0: int, patch: NDArray[np.bool_]) -> None:
        if self._capture_depth > 0 and self._capture_mask is not None:
            ph, pw = patch.shape
            self._capture_mask[y0 : y0 + ph, x0 : x0 + pw] |= patch
            return
        ys, xs = np.nonzero(patch)
        if len(xs) == 0:
            return
        px0, px1 = int(xs.min()), int(xs.max()) + 1
        py0, py1 = int(ys.min()), int(ys.max()) + 1
        self._last_bounds = (x0 + px0, y0 + py0, px1 - px0, py1 - py0)
        self._last_patch = patch[py0:py1, px0:px1].copy()

    @property
    def maps(self) -> SurfaceMaps | None:
        """Optional companion normal and height maps when `track_maps=True`."""
        return self._maps

    @property
    def has_maps(self) -> bool:
        """Return True when normal/height map tracking is active on this surface."""
        return self._maps is not None

    def in_bounds(self, x: int | float, y: int | float) -> bool:
        """Return True if integer-truncated `(x, y)` lies inside `[0, width) x [0, height)`."""
        ix = int(x)
        iy = int(y)
        return 0 <= ix < self.width and 0 <= iy < self.height

    def get(self, x: int | float, y: int | float) -> int:
        """Read palette index at `(x, y)` or return `TRANSPARENT_INDEX` when out of bounds."""
        ix = int(x)
        iy = int(y)
        if ix < 0 or ix >= self.width or iy < 0 or iy >= self.height:
            return TRANSPARENT_INDEX
        return int(self.data[iy, ix])

    def put(self, x: int | float, y: int | float, color: int) -> None:
        """Write palette index at integer-truncated `(x, y)`, ignoring out-of-bounds coords."""
        # INVARIANT: Truncate to integer grid and clamp OOB silently to prevent mixels.
        c = _normalize_index(color)
        ix = int(x)
        iy = int(y)
        if ix < 0 or ix >= self.width or iy < 0 or iy >= self.height:
            return
        self.data[iy, ix] = c
        if self._maps is not None:
            self._maps.write_pixel(ix, iy, erase=(c == TRANSPARENT_INDEX))
        self._record_last_rect(ix, iy, 1, 1)

    def erase(self, x: int | float, y: int | float) -> None:
        """Clear a single pixel to `TRANSPARENT_INDEX`."""
        self.put(x, y, TRANSPARENT_INDEX)

    def clear(self, color: int = TRANSPARENT_INDEX) -> None:
        """Fill the entire surface with `color` (defaults to transparent `255`)."""
        c = _normalize_index(color)
        self.data.fill(c)
        if self._maps is not None:
            self._maps.clear(erase=(c == TRANSPARENT_INDEX))

    def clone(self) -> IndexedSurface:
        """Return an independent deep copy of this surface."""
        return IndexedSurface(
            self.width,
            self.height,
            self.data,
            initial_maps=self._maps,
        )

    def _hspan(self, x0: int, x1: int, y: int, color: int) -> None:
        if y < 0 or y >= self.height:
            return
        start = max(0, x0)
        end = min(self.width - 1, x1)
        if start > end:
            return
        self.data[y, start : end + 1] = color
        if self._maps is not None:
            self._maps.write_span(start, end, y, erase=(color == TRANSPARENT_INDEX))
        self._record_last_rect(start, y, end - start + 1, 1)

    def rect(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a filled or 1px-stroked axis-aligned rectangle."""
        c = _normalize_index(color)
        ix = int(x)
        iy = int(y)
        iw = int(w)
        ih = int(h)
        if iw <= 0 or ih <= 0:
            return

        if fill:
            x0 = max(0, ix)
            y0 = max(0, iy)
            x1 = min(self.width, ix + iw)
            y1 = min(self.height, iy + ih)
            if x0 < x1 and y0 < y1:
                self.data[y0:y1, x0:x1] = c
                if self._maps is not None:
                    self._maps.write_rect(x0, y0, x1, y1, erase=(c == TRANSPARENT_INDEX))
                self._record_last_rect(x0, y0, x1 - x0, y1 - y0)
            return

        with self.capture_last_op():
            x_end = ix + iw - 1
            y_end = iy + ih - 1
            self._hspan(ix, x_end, iy, c)
            if y_end != iy:
                self._hspan(ix, x_end, y_end, c)
            for py in range(iy + 1, y_end):
                self.put(ix, py, c)
                if x_end != ix:
                    self.put(x_end, py, c)

    def rounded_rect(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        radius: int,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a pixel-crisp rounded rectangle using integer corner radius."""
        c = _normalize_index(color)
        ix = int(x)
        iy = int(y)
        iw = int(w)
        ih = int(h)
        if iw <= 0 or ih <= 0:
            return

        r = max(0, min(int(radius), iw // 2, ih // 2))
        if r == 0:
            self.rect(ix, iy, iw, ih, c, fill=fill)
            return

        with self.capture_last_op():
            if fill:
                self._fill_rounded_rect(ix, iy, iw, ih, r, c)
            else:
                self._stroke_rounded_rect(ix, iy, iw, ih, r, c)

    def _fill_rounded_rect(self, ix: int, iy: int, iw: int, ih: int, r: int, c: int) -> None:
        x_end = ix + iw - 1
        y_end = iy + ih - 1
        for py in range(iy, y_end + 1):
            dy = 0
            if py < iy + r:
                dy = (iy + r) - py
            elif py > y_end - r:
                dy = py - (y_end - r)
            inset = 0
            if dy > 0:
                while inset <= r and (r - inset) * (r - inset) + dy * dy > r * r:
                    inset += 1
            self._hspan(ix + inset, x_end - inset, py, c)

    def _stroke_rounded_rect(self, ix: int, iy: int, iw: int, ih: int, r: int, c: int) -> None:
        x_end = ix + iw - 1
        y_end = iy + ih - 1
        self._hspan(ix + r, x_end - r, iy, c)
        self._hspan(ix + r, x_end - r, y_end, c)
        for py in range(iy + r, y_end - r + 1):
            self.put(ix, py, c)
            self.put(x_end, py, c)

        cx_l = ix + r
        cx_r = x_end - r
        cy_t = iy + r
        cy_b = y_end - r
        px = r
        py = 0
        err = 1 - r
        while px >= py:
            for ox, oy in ((px, py), (py, px)):
                self.put(cx_l - ox, cy_t - oy, c)
                self.put(cx_r + ox, cy_t - oy, c)
                self.put(cx_l - ox, cy_b + oy, c)
                self.put(cx_r + ox, cy_b + oy, c)
            py += 1
            if err < 0:
                err += 2 * py + 1
            else:
                px -= 1
                err += 2 * (py - px) + 1

    def line(
        self,
        x0: int | float,
        y0: int | float,
        x1: int | float,
        y1: int | float,
        color: int,
    ) -> None:
        """Draw an integer Bresenham line between `(x0, y0)` and `(x1, y1)`."""
        c = _normalize_index(color)
        ix0 = int(x0)
        iy0 = int(y0)
        ix1 = int(x1)
        iy1 = int(y1)

        if iy0 == iy1:
            self._hspan(min(ix0, ix1), max(ix0, ix1), iy0, c)
            return

        w = self.width
        h = self.height
        data = self.data
        dx = abs(ix1 - ix0)
        dy = -abs(iy1 - iy0)
        sx = 1 if ix0 < ix1 else -1
        sy = 1 if iy0 < iy1 else -1
        err = dx + dy

        with self.capture_last_op():
            while True:
                if 0 <= ix0 < w and 0 <= iy0 < h:
                    data[iy0, ix0] = c
                    if self._maps is not None:
                        self._maps.write_pixel(ix0, iy0, erase=(c == TRANSPARENT_INDEX))
                    self._record_last_rect(ix0, iy0, 1, 1)
                if ix0 == ix1 and iy0 == iy1:
                    break
                e2 = 2 * err
                if e2 >= dy:
                    err += dy
                    ix0 += sx
                if e2 <= dx:
                    err += dx
                    iy0 += sy

    def circle(
        self,
        cx: int | float,
        cy: int | float,
        radius: int,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw an integer midpoint circle centered at `(cx, cy)`."""
        c = _normalize_index(color)
        icx = int(cx)
        icy = int(cy)
        r = int(radius)
        if r < 0:
            return
        if r == 0:
            self.put(icx, icy, c)
            return

        with self.capture_last_op():
            x = r
            y = 0
            err = 1 - r
            while x >= y:
                if fill:
                    self._hspan(icx - x, icx + x, icy + y, c)
                    self._hspan(icx - x, icx + x, icy - y, c)
                    self._hspan(icx - y, icx + y, icy + x, c)
                    self._hspan(icx - y, icx + y, icy - x, c)
                else:
                    self._plot_octants(icx, icy, x, y, c)
                y += 1
                if err < 0:
                    err += 2 * y + 1
                else:
                    x -= 1
                    err += 2 * (y - x) + 1

    def _plot_octants(self, cx: int, cy: int, x: int, y: int, color: int) -> None:
        for px, py in (
            (cx + x, cy + y),
            (cx - x, cy + y),
            (cx + x, cy - y),
            (cx - x, cy - y),
            (cx + y, cy + x),
            (cx - y, cy + x),
            (cx + y, cy - x),
            (cx - y, cy - x),
        ):
            self.put(px, py, color)

    def ellipse(
        self,
        cx: int | float,
        cy: int | float,
        rx: int,
        ry: int,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw an integer midpoint ellipse centered at `(cx, cy)`."""
        c = _normalize_index(color)
        icx = int(cx)
        icy = int(cy)
        irx = int(rx)
        iry = int(ry)
        if irx < 0 or iry < 0:
            return
        if irx == 0:
            self.line(icx, icy - iry, icx, icy + iry, c)
            return
        if iry == 0:
            self.line(icx - irx, icy, icx + irx, icy, c)
            return

        with self.capture_last_op():
            rx2 = irx * irx
            ry2 = iry * iry
            two_rx2 = 2 * rx2
            two_ry2 = 2 * ry2

            x = 0
            y = iry
            px = 0
            py = two_rx2 * y
            d1 = ry2 - (rx2 * iry) + (0.25 * rx2)
            while px < py:
                self._emit_ellipse_points(icx, icy, x, y, c, fill=fill)
                x += 1
                px += two_ry2
                if d1 < 0:
                    d1 += ry2 + px
                else:
                    y -= 1
                    py -= two_rx2
                    d1 += ry2 + px - py

            d2 = (ry2 * (x + 0.5) * (x + 0.5)) + (rx2 * (y - 1) * (y - 1)) - (rx2 * ry2)
            while y >= 0:
                self._emit_ellipse_points(icx, icy, x, y, c, fill=fill)
                y -= 1
                py -= two_rx2
                if d2 > 0:
                    d2 += rx2 - py
                else:
                    x += 1
                    px += two_rx2
                    d2 += rx2 - py + px

    def _emit_ellipse_points(
        self,
        cx: int,
        cy: int,
        x: int,
        y: int,
        color: int,
        *,
        fill: bool,
    ) -> None:
        if fill:
            self._hspan(cx - x, cx + x, cy + y, color)
            if y != 0:
                self._hspan(cx - x, cx + x, cy - y, color)
            return
        self.put(cx + x, cy + y, color)
        self.put(cx - x, cy + y, color)
        self.put(cx + x, cy - y, color)
        self.put(cx - x, cy - y, color)

    def polygon(
        self,
        points: Sequence[tuple[int | float, int | float]],
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a filled or stroked polygon from a sequence of `(x, y)` vertices."""
        c = _normalize_index(color)
        if not points:
            return
        verts = [_round_point(pt) for pt in points]
        n = len(verts)
        if n == 1:
            self.put(verts[0][0], verts[0][1], c)
            return
        if n == 2:
            self.line(verts[0][0], verts[0][1], verts[1][0], verts[1][1], c)
            return

        with self.capture_last_op():
            if fill:
                min_y = max(0, min(vy for _, vy in verts))
                max_y = min(self.height - 1, max(vy for _, vy in verts))
                for y in range(min_y, max_y + 1):
                    xs: list[float] = []
                    for i in range(n):
                        ax, ay = verts[i]
                        bx, by = verts[(i + 1) % n]
                        if (ay <= y < by) or (by <= y < ay):
                            xs.append(ax + ((y - ay) * (bx - ax)) / (by - ay))
                    xs.sort()
                    for i in range(0, len(xs) - 1, 2):
                        self._hspan(round(xs[i]), round(xs[i + 1]), y, c)

            # INVARIANT: Stroke perimeter edges after scanline fill so horizontal or thin edges
            # are never dropped.
            for i in range(n):
                ax, ay = verts[i]
                bx, by = verts[(i + 1) % n]
                self.line(ax, ay, bx, by, c)

    def quad(
        self,
        p0: tuple[int | float, int | float],
        p1: tuple[int | float, int | float],
        p2: tuple[int | float, int | float],
        p3: tuple[int | float, int | float],
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a quadrilateral from four `(x, y)` vertices."""
        self.polygon((p0, p1, p2, p3), color, fill=fill)

    def fill(self, x: int | float, y: int | float, color: int) -> None:
        """Scanline 4-connected flood fill starting at `(x, y)`."""
        replacement = _normalize_index(color)
        ix = int(x)
        iy = int(y)
        if not self.in_bounds(ix, iy):
            return

        target = int(self.data[iy, ix])
        if target == replacement:
            return

        with self.capture_last_op():
            stack: list[tuple[int, int]] = [(ix, iy)]
            while stack:
                sx, sy = stack.pop()
                if int(self.data[sy, sx]) != target:
                    continue

                lx = sx
                while lx > 0 and int(self.data[sy, lx - 1]) == target:
                    lx -= 1
                rx = sx
                while rx < self.width - 1 and int(self.data[sy, rx + 1]) == target:
                    rx += 1

                self.data[sy, lx : rx + 1] = replacement
                if self._maps is not None:
                    self._maps.write_span(lx, rx, sy, erase=(replacement == TRANSPARENT_INDEX))
                self._record_last_rect(lx, sy, rx - lx + 1, 1)
                self._scan_neighbor_row(lx, rx, sy - 1, target, stack)
                self._scan_neighbor_row(lx, rx, sy + 1, target, stack)

    def _scan_neighbor_row(
        self,
        lx: int,
        rx: int,
        ny: int,
        target: int,
        stack: list[tuple[int, int]],
    ) -> None:
        if ny < 0 or ny >= self.height:
            return
        row = self.data[ny]
        span_active = False
        for px in range(lx, rx + 1):
            matches = int(row[px]) == target
            if matches and not span_active:
                stack.append((px, ny))
                span_active = True
            elif not matches:
                span_active = False

    def dither(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        color_a: int | None,
        color_b: int | None,
        *,
        pattern: DitherPattern = "bayer4",
        ratio: float = 0.5,
        mask: DitherMask = "all",
        region: RegionSpec = "all",
        only_colors: Sequence[int] | None = None,
    ) -> None:
        """Apply ordered Bayer 2x2/4x4 or checker dithering over a rectangular region."""
        ix, iy, iw, ih = int(x), int(y), int(w), int(h)
        if iw <= 0 or ih <= 0:
            return

        x0 = max(0, ix)
        y0 = max(0, iy)
        x1 = min(self.width, ix + iw)
        y1 = min(self.height, iy + ih)
        if x0 >= x1 or y0 >= y1:
            return

        base_mask: NDArray[np.bool_] | None = None
        if region == "last":
            last_full = self.last_mask
            if last_full is None:
                return
            base_mask = last_full[y0:y1, x0:x1]
        elif region != "all":
            msg = f"Unsupported region selector: {region!r}"
            raise ValueError(msg)

        apply_dither_region(
            self,
            x0,
            y0,
            x1,
            y1,
            color_a,
            color_b,
            pattern=pattern,
            ratio=ratio,
            mask=mask,
            only_colors=only_colors,
            base_mask=base_mask,
        )

    def spr(
        self,
        grid: Sequence[str],
        x: int | float,
        y: int | float,
        color_map: Mapping[str, int],
    ) -> None:
        """Stamp an ASCII sprite grid onto the surface at `(x, y)`."""
        with self.capture_last_op():
            ox = int(x)
            oy = int(y)
            for row_idx, line in enumerate(grid):
                for col_idx, ch in enumerate(line):
                    if ch in (".", " "):
                        continue
                    idx = color_map.get(ch)
                    if idx is not None and idx != TRANSPARENT_INDEX:
                        self.put(ox + col_idx, oy + row_idx, idx)

    def _overlap_bounds(
        self,
        src: IndexedSurface,
        dx: int | float,
        dy: int | float,
    ) -> tuple[int, int, int, int, int, int] | None:
        ox = int(dx)
        oy = int(dy)
        sx0 = max(0, -ox)
        sy0 = max(0, -oy)
        tx0 = max(0, ox)
        ty0 = max(0, oy)
        copy_w = min(src.width - sx0, self.width - tx0)
        copy_h = min(src.height - sy0, self.height - ty0)
        if copy_w <= 0 or copy_h <= 0:
            return None
        return sx0, sy0, tx0, ty0, copy_w, copy_h

    def blit_layer(
        self,
        src: IndexedSurface,
        dx: int | float = 0,
        dy: int | float = 0,
        *,
        z_offset: float = 0.0,
    ) -> None:
        """Composite non-transparent pixels from `src` onto this surface at `(dx, dy)`."""
        bounds = self._overlap_bounds(src, dx, dy)
        if bounds is None:
            return
        sx0, sy0, tx0, ty0, copy_w, copy_h = bounds

        src_patch = src.data[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
        dst_patch = self.data[ty0 : ty0 + copy_h, tx0 : tx0 + copy_w]
        opaque = src_patch != TRANSPARENT_INDEX
        dst_patch[opaque] = src_patch[opaque]
        self._record_last_patch(tx0, ty0, opaque)
        if self._maps is not None and src._maps is not None:
            self._maps.blit(
                src._maps,
                opaque,
                sx0,
                sy0,
                tx0,
                ty0,
                copy_w,
                copy_h,
                z_offset=z_offset,
            )

    def blit_under(
        self,
        src: IndexedSurface,
        dx: int | float = 0,
        dy: int | float = 0,
        *,
        z_offset: float = 0.0,
    ) -> None:
        """Composite non-transparent pixels from `src` only where destination is transparent."""
        bounds = self._overlap_bounds(src, dx, dy)
        if bounds is None:
            return
        sx0, sy0, tx0, ty0, copy_w, copy_h = bounds

        src_patch = src.data[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
        dst_patch = self.data[ty0 : ty0 + copy_h, tx0 : tx0 + copy_w]
        write_mask = (src_patch != TRANSPARENT_INDEX) & (dst_patch == TRANSPARENT_INDEX)
        dst_patch[write_mask] = src_patch[write_mask]
        self._record_last_patch(tx0, ty0, write_mask)
        if self._maps is not None and src._maps is not None:
            self._maps.blit(
                src._maps,
                write_mask,
                sx0,
                sy0,
                tx0,
                ty0,
                copy_w,
                copy_h,
                z_offset=z_offset,
            )

    def subtract_layer(
        self,
        src: IndexedSurface,
        dx: int | float = 0,
        dy: int | float = 0,
    ) -> None:
        """Clear destination pixels and surface maps where `src` is opaque."""
        bounds = self._overlap_bounds(src, dx, dy)
        if bounds is None:
            return
        sx0, sy0, tx0, ty0, copy_w, copy_h = bounds

        src_patch = src.data[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
        dst_patch = self.data[ty0 : ty0 + copy_h, tx0 : tx0 + copy_w]
        opaque = src_patch != TRANSPARENT_INDEX
        dst_patch[opaque] = TRANSPARENT_INDEX
        if self._maps is not None:
            self._maps.write_region_mask(tx0, ty0, tx0 + copy_w, ty0 + copy_h, opaque, erase=True)

    def mirror_x(self, source: MirrorSource = "left") -> None:
        """Mirror one horizontal half of the surface onto the opposite half."""
        half = self.width // 2
        if half <= 0:
            return
        if source == "left":
            self.data[:, self.width - half :] = self.data[:, half - 1 :: -1]
        elif source == "right":
            self.data[:, :half] = self.data[:, self.width - 1 : self.width - half - 1 : -1]
        else:
            msg = f"Invalid mirror source: {source!r}"
            raise ValueError(msg)
        if self._maps is not None:
            self._maps.mirror_x(source)

    def mirror_y(self, source: MirrorYSource = "top") -> None:
        """Mirror one vertical half of the surface onto the opposite half."""
        half = self.height // 2
        if half <= 0:
            return
        if source == "top":
            self.data[self.height - half :, :] = self.data[half - 1 :: -1, :]
        elif source == "bottom":
            self.data[:half, :] = self.data[self.height - 1 : self.height - half - 1 : -1, :]
        else:
            msg = f"Invalid mirror source: {source!r}"
            raise ValueError(msg)
        if self._maps is not None:
            self._maps.mirror_y(source)

    def flip_x(self) -> None:
        """Flip the entire surface horizontally in-place."""
        self.data[:] = self.data[:, ::-1]
        if self._maps is not None:
            self._maps.flip_x()

    def flip_y(self) -> None:
        """Flip the entire surface vertically in-place."""
        self.data[:] = self.data[::-1, :]
        if self._maps is not None:
            self._maps.flip_y()

    def _cardinal_opaque_masks(
        self,
    ) -> tuple[
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.bool_],
    ]:
        opaque = self.data != TRANSPARENT_INDEX
        padded = np.pad(opaque, 1, mode="constant", constant_values=False)
        above = padded[:-2, 1:-1]
        below = padded[2:, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]
        return opaque, above, below, left, right

    def auto_outline(self, outline_color: int) -> None:
        """Add a 1px 4-connected outline onto transparent pixels bordering opaque pixels."""
        c = _normalize_index(outline_color)
        opaque, above, below, left, right = self._cardinal_opaque_masks()
        border = (~opaque) & (above | below | left | right)
        self.data[border] = c
        if self._maps is not None:
            self._maps.write_global_mask(border, erase=(c == TRANSPARENT_INDEX))

    def sel_out(
        self,
        top_color: int,
        bottom_color: int | None = None,
        *,
        side_color: int | None = None,
    ) -> None:
        """Apply directional selective outlining around opaque pixels."""
        c_top = _normalize_index(top_color)
        c_bot = _normalize_index(bottom_color) if bottom_color is not None else c_top
        c_side = _normalize_index(side_color) if side_color is not None else c_bot

        opaque, above, below, left, right = self._cardinal_opaque_masks()
        transparent = ~opaque
        side_mask = transparent & (left | right) & (~below) & (~above)
        bot_mask = transparent & above & (~below)
        top_mask = transparent & below

        self.data[side_mask] = c_side
        self.data[bot_mask] = c_bot
        self.data[top_mask] = c_top
        if self._maps is not None:
            self._maps.write_global_mask(side_mask, erase=(c_side == TRANSPARENT_INDEX))
            self._maps.write_global_mask(bot_mask, erase=(c_bot == TRANSPARENT_INDEX))
            self._maps.write_global_mask(top_mask, erase=(c_top == TRANSPARENT_INDEX))

    def selective_outline(
        self,
        outer_color: int,
        inner_color: int | None = None,
        *,
        bounds: tuple[int, int, int, int] | None = None,
        ignore_colors: Sequence[int] | None = None,
        region: RegionSpec = "all",
    ) -> None:
        """Outline outer alpha boundaries and optional interior material seams."""
        c_outer = _normalize_index(outer_color)
        c_inner = _normalize_index(inner_color) if inner_color is not None else None

        bounds_mask = np.ones((self.height, self.width), dtype=bool)
        if bounds is not None:
            bx, by, bw, bh = bounds
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(self.width, int(bx) + int(bw))
            y1 = min(self.height, int(by) + int(bh))
            bounds_mask.fill(False)
            if x0 < x1 and y0 < y1:
                bounds_mask[y0:y1, x0:x1] = True

        active_region = bounds_mask
        if region == "last":
            last_full = self.last_mask
            if last_full is None:
                return
            active_region = bounds_mask & last_full
        elif region != "all":
            msg = f"Unsupported region selector: {region!r}"
            raise ValueError(msg)

        snapshot = self.data.copy()
        opaque = snapshot != TRANSPARENT_INDEX
        active = opaque & active_region
        if ignore_colors is not None:
            ignored = np.isin(snapshot, [_normalize_index(c) for c in ignore_colors])
            active = active & (~ignored)

        padded = np.pad(active, 1, mode="constant", constant_values=False)
        above = padded[:-2, 1:-1]
        below = padded[2:, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]

        # INVARIANT: Outer silhouette writes only onto transparent pixels.
        outer_mask = (~opaque) & bounds_mask & (above | below | left | right)
        self.data[outer_mask] = c_outer
        if self._maps is not None:
            self._maps.write_global_mask(outer_mask, erase=(c_outer == TRANSPARENT_INDEX))

        if c_inner is None:
            return

        # INVARIANT: Interior seams check top/left neighbors for 1px material dividers.
        data_pad = np.pad(snapshot, 1, mode="constant", constant_values=TRANSPARENT_INDEX)
        above_vals = data_pad[:-2, 1:-1]
        left_vals = data_pad[1:-1, :-2]
        seam_above = active & above & (snapshot != above_vals)
        seam_left = active & left & (snapshot != left_vals)
        seam_mask = (seam_above | seam_left) & (snapshot != c_outer) & (snapshot != c_inner)
        self.data[seam_mask] = c_inner

    def edge_mask(
        self,
        top_color: int | None = None,
        bottom_color: int | None = None,
    ) -> None:
        """Recolor top and/or bottom exposed opaque edge pixels for bevels and rims."""
        c_top = _normalize_index(top_color) if top_color is not None else None
        c_bot = _normalize_index(bottom_color) if bottom_color is not None else None
        if c_top is None and c_bot is None:
            return

        opaque, above, below, _left, _right = self._cardinal_opaque_masks()
        above_empty = opaque & (~above)
        below_empty = opaque & (~below)

        if c_bot is not None:
            self.data[below_empty] = c_bot
        if c_top is not None:
            self.data[above_empty] = c_top

    def edge_filter(
        self,
        direction: EdgeDirection,
        color: int,
        *,
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
        region: RegionSpec = "all",
    ) -> int:
        """Recolor exposed opaque edge pixels facing `direction` and return pixel count."""
        c = _normalize_index(color)
        opaque, above, below, left, right = self._cardinal_opaque_masks()
        if direction == "top":
            edge_mask = opaque & (~above)
        elif direction == "bottom":
            edge_mask = opaque & (~below)
        elif direction == "left":
            edge_mask = opaque & (~left)
        elif direction == "right":
            edge_mask = opaque & (~right)
        elif direction == "top_left":
            edge_mask = opaque & ((~above) | (~left))
        else:
            msg = f"Unsupported edge direction: {direction!r}"
            raise ValueError(msg)

        if bounds is not None:
            bx, by, bw, bh = bounds
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(self.width, int(bx) + int(bw))
            y1 = min(self.height, int(by) + int(bh))
            bmask = np.zeros((self.height, self.width), dtype=bool)
            if x0 < x1 and y0 < y1:
                bmask[y0:y1, x0:x1] = True
            edge_mask &= bmask

        if region == "last":
            last_full = self.last_mask
            if last_full is None:
                return 0
            edge_mask &= last_full
        elif region != "all":
            msg = f"Unsupported region selector: {region!r}"
            raise ValueError(msg)

        if only_colors is not None:
            edge_mask &= only_colors_mask(self.data, only_colors)

        count = int(np.count_nonzero(edge_mask))
        if count == 0:
            return 0
        self.data[edge_mask] = c
        return count

    def rim_light(
        self,
        color: int,
        *,
        direction: EdgeDirection = "top_left",
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
        region: RegionSpec = "all",
    ) -> int:
        """Apply a directional 1px rim highlight along exposed silhouette edges."""
        return self.edge_filter(
            direction,
            color,
            bounds=bounds,
            only_colors=only_colors,
            region=region,
        )

    def bevel_rect(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        ramp: Sequence[int],
        *,
        thickness: int = 1,
        lighting_angle: LightingAngle = "top-left",
        recessed: bool = False,
        outline: int | None = None,
    ) -> None:
        """Draw a filled rectangle with directional bevel highlights and shadows from `ramp`."""
        if not ramp:
            msg = "bevel_rect requires at least one color in ramp"
            raise ValueError(msg)
        if thickness < 1:
            msg = f"bevel_rect thickness must be >= 1, got {thickness}"
            raise ValueError(msg)

        ix, iy, iw, ih = int(x), int(y), int(w), int(h)
        if iw <= 0 or ih <= 0:
            return

        ramp_idx = [_normalize_index(c) for c in ramp]
        if outline is not None:
            outline_idx = _normalize_index(outline)
            if iw < 3 or ih < 3:
                self.rect(ix, iy, iw, ih, outline_idx, fill=True)
                return
            self.rect(ix, iy, iw, ih, outline_idx, fill=False)
            ix += 1
            iy += 1
            iw -= 2
            ih -= 2

        if len(ramp_idx) == 1:
            self.rect(ix, iy, iw, ih, ramp_idx[0], fill=True)
            return

        shadow = ramp_idx[0]
        highlight = ramp_idx[-1]
        mid = ramp_idx[len(ramp_idx) // 2]
        if recessed:
            shadow, highlight = highlight, shadow

        self.rect(ix, iy, iw, ih, mid, fill=True)
        t_max = min(thickness, iw // 2, ih // 2)
        for t in range(t_max):
            rx = ix + t
            ry = iy + t
            rw = iw - 2 * t
            rh = ih - 2 * t
            x_end = rx + rw - 1
            y_end = ry + rh - 1
            if lighting_angle == "top-left":
                self._hspan(rx, x_end, y_end, shadow)
                self.line(x_end, ry, x_end, y_end, shadow)
                self._hspan(rx, x_end, ry, highlight)
                self.line(rx, ry, rx, y_end, highlight)
            elif lighting_angle == "top-right":
                self._hspan(rx, x_end, y_end, shadow)
                self.line(rx, ry, rx, y_end, shadow)
                self._hspan(rx, x_end, ry, highlight)
                self.line(x_end, ry, x_end, y_end, highlight)
            else:  # "top"
                self._hspan(rx, x_end, y_end, shadow)
                self._hspan(rx, x_end, ry, highlight)

    def shade_volume(
        self,
        ramp: Sequence[int],
        *,
        lighting_angle: LightingAngle = "top-left",
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
        dither: bool = False,
        preserve_outline: bool = True,
        outline_color: int | None = None,
        region: RegionSpec = "all",
    ) -> int:
        """Directionally shade opaque pixels across `ramp` (dark-to-light) by `lighting_angle`."""
        if not ramp:
            msg = "shade_volume requires at least one color in ramp"
            raise ValueError(msg)

        ramp_idx = np.array([_normalize_index(c) for c in ramp], dtype=np.uint8)
        if bounds is None:
            x0, y0, x1, y1 = 0, 0, self.width, self.height
        else:
            bx, by, bw, bh = bounds
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(self.width, int(bx) + int(bw))
            y1 = min(self.height, int(by) + int(bh))
        if x0 >= x1 or y0 >= y1:
            return 0

        patch = self.data[y0:y1, x0:x1]
        eligible = patch != TRANSPARENT_INDEX
        if region == "last":
            last_full = self.last_mask
            if last_full is None:
                return 0
            eligible &= last_full[y0:y1, x0:x1]
        elif region != "all":
            msg = f"Unsupported region selector: {region!r}"
            raise ValueError(msg)
        if only_colors is not None:
            allowed = np.isin(
                patch,
                np.array([_normalize_index(c) for c in only_colors], dtype=np.uint8),
            )
            eligible &= allowed
        if preserve_outline and outline_color is not None:
            eligible &= patch != _normalize_index(outline_color)

        ys, xs = np.nonzero(eligible)
        count = len(xs)
        if count == 0:
            return 0
        if len(ramp_idx) == 1:
            patch[ys, xs] = ramp_idx[0]
            return count

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        x_span = x_max - x_min
        y_span = y_max - y_min
        nx = (
            ((xs.astype(np.float64) - x_min) / float(x_span)) * 2.0 - 1.0
            if x_span > 0
            else np.zeros(count, dtype=np.float64)
        )
        ny = (
            ((ys.astype(np.float64) - y_min) / float(y_span)) * 2.0 - 1.0
            if y_span > 0
            else np.zeros(count, dtype=np.float64)
        )

        if lighting_angle == "top-left":
            lx, ly = -1.0, -1.0
        elif lighting_angle == "top-right":
            lx, ly = 1.0, -1.0
        else:  # "top"
            lx, ly = 0.0, -1.0

        max_abs = abs(lx) + abs(ly)
        t = ((nx * lx + ny * ly) / max_abs + 1.0) * 0.5
        if dither:
            thresholds = compute_dither_thresholds(x0, y0, x1 - x0, y1 - y0, pattern="bayer4")
            t = t + (thresholds[ys, xs] - 0.5) / float(len(ramp_idx))

        bins = np.clip((t * len(ramp_idx)).astype(np.int64), 0, len(ramp_idx) - 1)
        patch[ys, xs] = ramp_idx[bins]
        return count

    def _draw_curve_points(
        self,
        raw_points: Sequence[tuple[int, int]],
        color: int,
    ) -> None:
        """Rasterize an 8-connected integer curve with L-corner jaggy thinning."""
        if not raw_points:
            return
        dedup: list[tuple[int, int]] = []
        for pt in raw_points:
            if not dedup or dedup[-1] != pt:
                dedup.append(pt)
        if len(dedup) == 1:
            self.put(dedup[0][0], dedup[0][1], color)
            return

        # Fill any gaps > 1px via Bresenham so the curve is strictly 8-connected.
        connected: list[tuple[int, int]] = [dedup[0]]
        for x1, y1 in dedup[1:]:
            x0, y0 = connected[-1]
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            if dx <= 1 and dy <= 1:
                connected.append((x1, y1))
            else:
                sx = 1 if x0 < x1 else -1
                sy = 1 if y0 < y1 else -1
                err = dx - dy
                cx, cy = x0, y0
                while cx != x1 or cy != y1:
                    e2 = 2 * err
                    if e2 > -dy:
                        err -= dy
                        cx += sx
                    if e2 < dx:
                        err += dx
                        cy += sy
                    connected.append((cx, cy))

        # Thin redundant 4-connected L-corners into crisp 8-connected diagonals.
        thinned: list[tuple[int, int]] = []
        for pt in connected:
            thinned.append(pt)
            while len(thinned) >= 3:
                ax, ay = thinned[-3]
                bx, by = thinned[-2]
                cx, cy = thinned[-1]
                if (
                    abs(cx - ax) == 1
                    and abs(cy - ay) == 1
                    and ((bx == ax and by == cy) or (bx == cx and by == ay))
                ):
                    thinned.pop(-2)
                else:
                    break

        with self.capture_last_op():
            for px, py in thinned:
                self.put(px, py, color)

    def bezier(
        self,
        points: Sequence[tuple[int | float, int | float]],
        color: int,
        *,
        steps: int | None = None,
    ) -> None:
        """Draw a crisp 1px quadratic/cubic (or N-point) Bezier curve."""
        c = _normalize_index(color)
        n = len(points)
        if n == 0:
            return
        if n == 1:
            self.put(round(points[0][0]), round(points[0][1]), c)
            return
        if n == 2:
            self.line(
                round(points[0][0]),
                round(points[0][1]),
                round(points[1][0]),
                round(points[1][1]),
                c,
            )
            return

        sampled = _sample_bezier_points(points, steps=steps)
        self._draw_curve_points(sampled, c)

    def arc(
        self,
        cx: int | float,
        cy: int | float,
        radius: int,
        start_deg: float,
        end_deg: float,
        color: int,
        *,
        rx: int | None = None,
        ry: int | None = None,
    ) -> None:
        """Draw a crisp 1px circular or elliptical arc between `start_deg` and `end_deg`."""
        c = _normalize_index(color)
        irx = int(radius) if rx is None else int(rx)
        iry = int(radius) if ry is None else int(ry)
        if irx < 0 or iry < 0:
            return
        fcx = float(cx)
        fcy = float(cy)
        if irx == 0 and iry == 0:
            self.put(round(fcx), round(fcy), c)
            return

        start_rad = math.radians(float(start_deg))
        end_rad = math.radians(float(end_deg))
        span = abs(end_rad - start_rad)
        n_steps = max(8, math.ceil(max(irx, iry, 1) * span * 2.5))
        sampled: list[tuple[int, int]] = []
        for i in range(n_steps + 1):
            t = i / n_steps
            ang = start_rad + (end_rad - start_rad) * t
            px = round(fcx + irx * math.cos(ang))
            py = round(fcy + iry * math.sin(ang))
            sampled.append((px, py))
        self._draw_curve_points(sampled, c)

    def capsule(
        self,
        x0: int | float,
        y0: int | float,
        x1: int | float,
        y1: int | float,
        radius: int,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a filled or 1px-stroked capsule (rounded segment) from `(x0, y0)` to `(x1, y1)`."""
        c = _normalize_index(color)
        r = int(radius)
        if r < 0:
            return
        ix0, iy0 = round(x0), round(y0)
        ix1, iy1 = round(x1), round(y1)
        if r == 0:
            self.line(ix0, iy0, ix1, iy1, c)
            return
        vx = float(ix1 - ix0)
        vy = float(iy1 - iy0)
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq == 0.0:
            self.circle(ix0, iy0, r, c, fill=fill)
            return

        bx0 = max(0, min(ix0, ix1) - r)
        by0 = max(0, min(iy0, iy1) - r)
        bx1 = min(self.width, max(ix0, ix1) + r + 1)
        by1 = min(self.height, max(iy0, iy1) + r + 1)
        if bx0 >= bx1 or by0 >= by1:
            return

        yy, xx = np.mgrid[by0:by1, bx0:bx1]
        t = np.clip(((xx - ix0) * vx + (yy - iy0) * vy) / seg_len_sq, 0.0, 1.0)
        dx = xx - (ix0 + t * vx)
        dy = yy - (iy0 + t * vy)
        inside = (dx * dx + dy * dy) <= (r * r + 1e-6)

        if fill:
            write_mask = inside
        else:
            padded = np.pad(inside, 1, mode="constant", constant_values=False)
            interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
            write_mask = inside & (~interior)

        self.data[by0:by1, bx0:bx1][write_mask] = c
        if self._maps is not None:
            self._maps.write_region_mask(
                bx0, by0, bx1, by1, write_mask, erase=(c == TRANSPARENT_INDEX)
            )
        self._record_last_patch(bx0, by0, write_mask)

    def cleanup_jaggies(
        self,
        *,
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
    ) -> int:
        """Remove redundant 1px L-corner jaggy pixels while preserving solid shapes."""
        if bounds is None:
            x0, y0, x1, y1 = 0, 0, self.width, self.height
        else:
            bx, by, bw, bh = bounds
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(self.width, int(bx) + int(bw))
            y1 = min(self.height, int(by) + int(bh))
        if x0 >= x1 or y0 >= y1:
            return 0

        allowed: set[int] | None = None
        if only_colors is not None:
            allowed = {_normalize_index(c) for c in only_colors}

        opaque = self.data != TRANSPARENT_INDEX
        removed = 0
        # INVARIANT: Remove a pixel only when two adjacent cardinal neighbors are opaque,
        # the opposite two cardinal neighbors are transparent, and the diagonal between
        # the two opaque cardinals is transparent (preserving all solid corners).
        for py in range(y0, y1):
            for px in range(x0, x1):
                if not opaque[py, px]:
                    continue
                if allowed is not None and int(self.data[py, px]) not in allowed:
                    continue
                n = py > 0 and bool(opaque[py - 1, px])
                s = py + 1 < self.height and bool(opaque[py + 1, px])
                w = px > 0 and bool(opaque[py, px - 1])
                e = px + 1 < self.width and bool(opaque[py, px + 1])
                nw = py > 0 and px > 0 and bool(opaque[py - 1, px - 1])
                ne = py > 0 and px + 1 < self.width and bool(opaque[py - 1, px + 1])
                sw = py + 1 < self.height and px > 0 and bool(opaque[py + 1, px - 1])
                se = py + 1 < self.height and px + 1 < self.width and bool(opaque[py + 1, px + 1])
                is_l_corner = (
                    (n and e and not s and not w and not ne)
                    or (n and w and not s and not e and not nw)
                    or (s and e and not n and not w and not se)
                    or (s and w and not n and not e and not sw)
                )
                if is_l_corner:
                    opaque[py, px] = False
                    self.data[py, px] = TRANSPARENT_INDEX
                    if self._maps is not None:
                        self._maps.write_pixel(px, py, erase=True)
                    removed += 1
        return removed

    def dilate(self, radius: int = 1, color: int | None = None) -> int:
        """Morphologically expand opaque pixels by `radius` and return newly filled count."""
        r = int(radius)
        if r <= 0:
            return 0
        snapshot = self.data.copy()
        opaque = snapshot != TRANSPARENT_INDEX
        if not np.any(opaque):
            return 0

        padded = np.pad(opaque, r, mode="constant", constant_values=False)
        data_pad = np.pad(snapshot, r, mode="constant", constant_values=TRANSPARENT_INDEX)
        h, w = self.height, self.width
        expanded = np.zeros((h, w), dtype=bool)
        best_dist = np.full((h, w), r * r + 1, dtype=np.int32)
        nearest_color = snapshot.copy()
        offsets = sorted(
            (dy * dy + dx * dx, dy, dx)
            for dy in range(-r, r + 1)
            for dx in range(-r, r + 1)
            if 0 < dy * dy + dx * dx <= r * r
        )
        for d2, dy, dx in offsets:
            sy = r + dy
            sx = r + dx
            shifted_op = padded[sy : sy + h, sx : sx + w]
            expanded |= shifted_op
            if color is None:
                take = (~opaque) & shifted_op & (d2 < best_dist)
                if np.any(take):
                    best_dist[take] = d2
                    nearest_color[take] = data_pad[sy : sy + h, sx : sx + w][take]

        added = expanded & (~opaque)
        count = int(np.count_nonzero(added))
        if count == 0:
            return 0
        if color is not None:
            c = _normalize_index(color)
            self.data[added] = c
            if self._maps is not None:
                self._maps.write_global_mask(added, erase=(c == TRANSPARENT_INDEX))
        else:
            self.data[added] = nearest_color[added]
            if self._maps is not None:
                self._maps.write_global_mask(added, erase=False)
        return count

    def erode(self, radius: int = 1) -> int:
        """Morphologically shrink opaque pixels by `radius` and return cleared count."""
        r = int(radius)
        if r <= 0:
            return 0
        opaque = self.data != TRANSPARENT_INDEX
        if not np.any(opaque):
            return 0

        h, w = self.height, self.width
        padded = np.pad(opaque, r, mode="constant", constant_values=False)
        surviving = opaque.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if 0 < dy * dy + dx * dx <= r * r:
                    surviving &= padded[r + dy : r + dy + h, r + dx : r + dx + w]

        removed = opaque & (~surviving)
        count = int(np.count_nonzero(removed))
        if count == 0:
            return 0
        self.data[removed] = TRANSPARENT_INDEX
        if self._maps is not None:
            self._maps.write_global_mask(removed, erase=True)
        return count

    def sweep(
        self,
        points: Sequence[tuple[int | float, int | float]],
        radius: int,
        color: int,
        *,
        bezier: bool = False,
        steps: int | None = None,
        shade: int | None = None,
        highlight: int | None = None,
        outline: int | None = None,
    ) -> None:
        """Sweep a circular cross-section of `radius` along a polyline or Bezier curve."""
        if not points or radius < 0:
            return
        c = _normalize_index(color)
        c_shade = _normalize_index(shade) if shade is not None else None
        c_hi = _normalize_index(highlight) if highlight is not None else None
        c_out = _normalize_index(outline) if outline is not None else None

        if bezier and len(points) >= 3:
            path: list[tuple[int, int]] = _sample_bezier_points(points, steps=steps)
        else:
            path = [(round(p[0]), round(p[1])) for p in points]

        tmp = IndexedSurface(self.width, self.height, track_maps=self.has_maps)
        if self._maps is not None and tmp._maps is not None:
            tmp._maps.active_normal = self._maps.active_normal
            tmp._maps.active_height = self._maps.active_height
            tmp._maps.height_plane = self._maps.height_plane

        if len(path) == 1:
            tmp.circle(path[0][0], path[0][1], radius, c, fill=True)
        else:
            for p0, p1 in itertools.pairwise(path):
                tmp.capsule(p0[0], p0[1], p1[0], p1[1], radius, c, fill=True)

        if c_hi is not None or c_shade is not None:
            tmp.edge_mask(top_color=c_hi, bottom_color=c_shade)
        if c_out is not None:
            tmp.auto_outline(c_out)

        self.blit_layer(tmp, 0, 0)


def _sample_bezier_points(
    points: Sequence[tuple[int | float, int | float]],
    *,
    steps: int | None = None,
) -> list[tuple[int, int]]:
    """Discretize a Bezier control polygon into integer `(x, y)` samples via de Casteljau."""
    n = len(points)
    ctrl = [(float(p[0]), float(p[1])) for p in points]
    if steps is None:
        chord = sum(
            math.hypot(ctrl[i + 1][0] - ctrl[i][0], ctrl[i + 1][1] - ctrl[i][1])
            for i in range(n - 1)
        )
        n_steps = max(8, math.ceil(chord * 3.0))
    else:
        n_steps = max(1, int(steps))

    sampled: list[tuple[int, int]] = []
    for i in range(n_steps + 1):
        t = i / n_steps
        work = list(ctrl)
        for k in range(1, n):
            for j in range(n - k):
                x = work[j][0] + (work[j + 1][0] - work[j][0]) * t
                y = work[j][1] + (work[j + 1][1] - work[j][1]) * t
                work[j] = (x, y)
        sampled.append((round(work[0][0]), round(work[0][1])))
    return sampled


def orphan_pixel_mask(surface: IndexedSurface) -> NDArray[np.bool_]:
    """Return a boolean mask of opaque pixels with zero 8-connected opaque neighbors."""
    opaque = surface.data != TRANSPARENT_INDEX
    if not np.any(opaque):
        return np.zeros_like(opaque, dtype=bool)

    # INVARIANT: An orphan pixel is an opaque pixel with zero 8-connected opaque neighbors.
    padded = np.pad(opaque.astype(np.uint8), 1, mode="constant", constant_values=0)
    neighbor_sum = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return np.asarray(opaque & (neighbor_sum == 0), dtype=bool)
