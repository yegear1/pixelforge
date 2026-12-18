"""Ephemeral reference image proportion and palette-quantized ASCII sketch analyzer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pixelforge.core.palette import hex_to_rgb
from pixelforge.core.palette_stub import palette_stub_class_name
from pixelforge.core.types import TRANSPARENT_INDEX, AssetKind, PaletteColor, StylePack

ResampleMode = Literal["auto", "pixel-snap", "lanczos"]
DitherMode = Literal["none", "bayer4", "floyd-steinberg"]

_ASCII_SYMBOLS = "#@%*=+:-~^!&?$0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_TRANSPARENT_CHAR = "."
_MAX_SKETCH_DIM = 512
_NON_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")
_GRID_BOUNDARY_RATIO: Final[float] = 1.5
_DEFAULT_DITHER_STRENGTH: Final[dict[DitherMode, float]] = {
    "none": 0.0,
    "bayer4": 0.25,
    "floyd-steinberg": 0.35,
}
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
    / 16.0
) - 0.5


@dataclass(frozen=True)
class PaletteTokenCount:
    """Histogram entry for a quantized `StylePack` palette token."""

    token: str
    index: int
    hex: str
    pixels: int
    percentage: float


@dataclass(frozen=True)
class ReferenceAnalysis:
    """Ephemeral proportion, palette histogram, and ASCII sketch of a reference image."""

    source_width: int
    source_height: int
    aspect_ratio: float
    simplified_ratio: str
    target_width: int
    target_height: int
    style_id: str
    histogram: tuple[PaletteTokenCount, ...]
    legend: dict[str, str]
    ascii_sketch: tuple[str, ...]
    opaque_bbox: tuple[int, int, int, int] | None = None
    trim_bbox: tuple[int, int, int, int] | None = None
    resample_mode: str = "auto"
    dither_mode: str = "none"

    def format_report(self) -> str:
        """Format the ephemeral analysis as human- and agent-readable text."""
        lines = [
            "# EPHEMERAL REFERENCE SKETCH — DO NOT IMPORT INTO assets/ OR COMMIT TO GIT",
            f"style: {self.style_id}",
            (
                f"source: {self.source_width}x{self.source_height} "
                f"(ratio {self.aspect_ratio:.4f}, {self.simplified_ratio})"
            ),
            (
                f"sketch: {self.target_width}x{self.target_height} "
                f"(resample={self.resample_mode}, dither={self.dither_mode})"
            ),
        ]
        if self.trim_bbox is not None:
            lines.append(f"trim_bbox: {self.trim_bbox}")
        lines.extend(["", "palette_histogram:"])
        sym_by_token = {token: sym for sym, token in self.legend.items()}
        for entry in self.histogram:
            sym = sym_by_token.get(entry.token, "?")
            lines.append(
                f"  [{sym}] {entry.token:<20} {entry.hex}  "
                f"{entry.pixels:>5} px ({entry.percentage:5.1f}%)"
            )
        if not self.histogram:
            lines.append("  (no opaque pixels)")
        lines.append("")
        lines.append("ascii_sketch:")
        lines.extend(self.ascii_sketch)
        return "\n".join(lines)


def parse_sketch_size(raw: str) -> tuple[int, int]:
    """Parse a `WxH` sketch dimension string into `(width, height)`."""
    parts = raw.lower().split("x")
    if len(parts) != 2:
        msg = f"Invalid --size {raw!r}; expected WxH (e.g. 32x32 or 64x64)"
        raise ValueError(msg)
    try:
        width = int(parts[0].strip())
        height = int(parts[1].strip())
    except ValueError as exc:
        msg = f"Invalid --size {raw!r}; width and height must be integers"
        raise ValueError(msg) from exc
    _validate_sketch_size(width, height)
    return width, height


def _validate_sketch_size(width: int, height: int) -> None:
    if width < 1 or height < 1 or width > _MAX_SKETCH_DIM or height > _MAX_SKETCH_DIM:
        msg = (
            f"Sketch size {width}x{height} out of bounds; "
            f"dimensions must be between 1 and {_MAX_SKETCH_DIM}"
        )
        raise ValueError(msg)


def _open_reference_image(source: Path | BinaryIO | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGBA")
    with Image.open(source) as img:
        return img.convert("RGBA")


def _srgb_to_oklab(rgb: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Convert `(..., 3)` uint8 sRGB values into perceptual `(L, a, b)` OKLab coordinates."""
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_cbrt = np.cbrt(l_cone)
    m_cbrt = np.cbrt(m_cone)
    s_cbrt = np.cbrt(s_cone)
    l_ok = 0.2104542553 * l_cbrt + 0.7936177850 * m_cbrt - 0.0040720468 * s_cbrt
    a_ok = 1.9779984951 * l_cbrt - 2.4285922050 * m_cbrt + 0.4505937099 * s_cbrt
    b_ok = 0.0259040371 * l_cbrt + 0.7827717662 * m_cbrt - 0.8086757660 * s_cbrt
    return np.stack((l_ok, a_ok, b_ok), axis=-1)


def _resolve_candidates(
    palette: tuple[PaletteColor, ...],
    *,
    include_emissive: bool,
) -> tuple[PaletteColor, ...]:
    if not palette:
        msg = "StylePack palette must contain at least one color"
        raise ValueError(msg)
    candidates = tuple(c for c in palette if include_emissive or "emissive" not in c.flags)
    return candidates if candidates else palette


def _axis_boundary_and_center_indices(
    src_len: int,
    target_len: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Compute 1D boundary and cell-center diff indices along an axis."""
    step = src_len / target_len
    limit = src_len - 2
    boundaries = np.array(
        [max(0, min(limit, round(idx * step) - 1)) for idx in range(1, target_len)],
        dtype=np.intp,
    )
    centers = np.array(
        [max(0, min(limit, round((idx + 0.5) * step))) for idx in range(target_len)],
        dtype=np.intp,
    )
    return boundaries, centers


def _axis_cell_centers(src_len: int, target_len: int) -> NDArray[np.intp]:
    """Compute integer sample coordinates at the center of each target cell."""
    step = src_len / target_len
    limit = src_len - 1
    return np.array(
        [max(0, min(limit, math.floor((idx + 0.5) * step))) for idx in range(target_len)],
        dtype=np.intp,
    )


def _has_periodic_pixel_grid(
    rgba: NDArray[np.uint8],
    target_w: int,
    target_h: int,
) -> bool:
    """Detect whether `rgba` contains upscaled pixel blocks matching `(target_w, target_h)`."""
    work_h, work_w, _ = rgba.shape
    if target_w < 2 or target_h < 2 or work_w < target_w * 2 or work_h < target_h * 2:
        return False

    arr = rgba.astype(np.float32)
    dx = np.mean(np.abs(arr[:, 1:, :] - arr[:, :-1, :]), axis=(0, 2))
    dy = np.mean(np.abs(arr[1:, :, :] - arr[:-1, :, :]), axis=(1, 2))

    bx, cx = _axis_boundary_and_center_indices(work_w, target_w)
    by, cy = _axis_boundary_and_center_indices(work_h, target_h)

    center_x = float(np.mean(dx[cx]))
    center_y = float(np.mean(dy[cy]))
    if center_x <= 1e-6 and center_y <= 1e-6:
        return True
    ratio_x = float(np.mean(dx[bx])) / max(center_x, 1e-6)
    ratio_y = float(np.mean(dy[by])) / max(center_y, 1e-6)
    return ratio_x >= _GRID_BOUNDARY_RATIO and ratio_y >= _GRID_BOUNDARY_RATIO


def _resample_rgba(
    rgba_img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    resample: ResampleMode,
) -> tuple[NDArray[np.uint8], str]:
    """Resample `rgba_img` to `(target_w, target_h)` using pixel-snap, Lanczos, or auto."""
    if resample not in ("auto", "pixel-snap", "lanczos"):
        msg = f"Invalid resample mode {resample!r}; expected 'auto', 'pixel-snap', or 'lanczos'"
        raise ValueError(msg)

    work_w, work_h = rgba_img.size
    if work_w <= target_w and work_h <= target_h:
        resized = rgba_img.resize((target_w, target_h), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8), "nearest"

    rgba_arr = np.asarray(rgba_img, dtype=np.uint8)
    use_pixel_snap = resample == "pixel-snap" or (
        resample == "auto" and _has_periodic_pixel_grid(rgba_arr, target_w, target_h)
    )
    if use_pixel_snap:
        xs = _axis_cell_centers(work_w, target_w)
        ys = _axis_cell_centers(work_h, target_h)
        return rgba_arr[np.ix_(ys, xs)].copy(), "pixel-snap"

    resized = rgba_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8), "lanczos"


def _bilateral_smooth_rgba(
    rgba: NDArray[np.uint8],
    *,
    radius: int = 1,
    sigma_s: float = 1.0,
    sigma_c: float = 14.0,
) -> NDArray[np.uint8]:
    """Apply edge-preserving bilateral smoothing to RGB channels while keeping alpha untouched."""
    rgb = rgba[:, :, :3].astype(np.float32)
    h, w, _ = rgb.shape
    padded = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    acc = np.zeros_like(rgb)
    w_sum = np.zeros((h, w, 1), dtype=np.float32)
    inv_2s2 = -0.5 / (sigma_s * sigma_s)
    inv_2c2 = -0.5 / (sigma_c * sigma_c)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = math.exp((dx * dx + dy * dy) * inv_2s2)
            neigh = padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            diff = neigh - rgb
            dc2 = np.sum(diff * diff, axis=2, keepdims=True)
            wt = np.float32(ws) * np.exp(dc2 * np.float32(inv_2c2))
            acc += neigh * wt
            w_sum += wt

    smoothed_rgb = np.clip(np.rint(acc / w_sum), 0, 255).astype(np.uint8)
    out = rgba.copy()
    out[:, :, :3] = smoothed_rgb
    return out


def _build_oklab_5bit_lut(
    pal_indices: NDArray[np.uint8],
    pal_lab: NDArray[np.float64],
) -> NDArray[np.uint8]:
    """Precompute a 32x32x32 sRGB->palette-index LUT in OKLab for fast error diffusion."""
    levels = np.linspace(4, 252, 32, dtype=np.uint8)
    grid = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_lab = _srgb_to_oklab(grid)
    sq_dist = np.sum((grid_lab[:, None, :] - pal_lab[None, :, :]) ** 2, axis=2)
    return pal_indices[np.argmin(sq_dist, axis=1)].reshape(32, 32, 32)


def _quantize_floyd_steinberg(
    rgba: NDArray[np.uint8],
    opaque_mask: NDArray[np.bool_],
    candidates: tuple[PaletteColor, ...],
    pal_indices: NDArray[np.uint8],
    pal_lab: NDArray[np.float64],
    strength: float,
) -> NDArray[np.uint8]:
    """Run deterministic Floyd-Steinberg dithering against a 32^3 OKLab palette LUT."""
    height, width, _ = rgba.shape
    out = np.full((height, width), TRANSPARENT_INDEX, dtype=np.uint8)
    lut = _build_oklab_5bit_lut(pal_indices, pal_lab).tolist()
    rgb_by_idx: dict[int, tuple[float, float, float]] = {}
    for color in candidates:
        cr, cg, cb = hex_to_rgb(color.hex)
        rgb_by_idx[color.index] = (float(cr), float(cg), float(cb))

    work = rgba[:, :, :3].astype(np.float64).copy()
    opaque_list = opaque_mask.tolist()
    for y in range(height):
        row_opaque = opaque_list[y]
        for x in range(width):
            if not row_opaque[x]:
                continue
            wr = float(work[y, x, 0])
            wg = float(work[y, x, 1])
            wb = float(work[y, x, 2])
            qr = max(0, min(255, int(wr + 0.5))) >> 3
            qg = max(0, min(255, int(wg + 0.5))) >> 3
            qb = max(0, min(255, int(wb + 0.5))) >> 3
            idx = int(lut[qr][qg][qb])
            out[y, x] = idx
            if strength <= 0.0:
                continue
            tr, tg, tb = rgb_by_idx[idx]
            er = (wr - tr) * strength
            eg = (wg - tg) * strength
            eb = (wb - tb) * strength
            if x + 1 < width and row_opaque[x + 1]:
                work[y, x + 1, 0] += er * (7.0 / 16.0)
                work[y, x + 1, 1] += eg * (7.0 / 16.0)
                work[y, x + 1, 2] += eb * (7.0 / 16.0)
            if y + 1 < height:
                next_opaque = opaque_list[y + 1]
                if x > 0 and next_opaque[x - 1]:
                    work[y + 1, x - 1, 0] += er * (3.0 / 16.0)
                    work[y + 1, x - 1, 1] += eg * (3.0 / 16.0)
                    work[y + 1, x - 1, 2] += eb * (3.0 / 16.0)
                if next_opaque[x]:
                    work[y + 1, x, 0] += er * (5.0 / 16.0)
                    work[y + 1, x, 1] += eg * (5.0 / 16.0)
                    work[y + 1, x, 2] += eb * (5.0 / 16.0)
                if x + 1 < width and next_opaque[x + 1]:
                    work[y + 1, x + 1, 0] += er * (1.0 / 16.0)
                    work[y + 1, x + 1, 1] += eg * (1.0 / 16.0)
                    work[y + 1, x + 1, 2] += eb * (1.0 / 16.0)
    return out


def _quantize_to_style(
    rgba: NDArray[np.uint8],
    palette: tuple[PaletteColor, ...],
    *,
    include_emissive: bool = False,
    dither: DitherMode = "none",
    dither_strength: float = 0.0,
) -> NDArray[np.uint8]:
    """Map an `(H, W, 4)` RGBA array to `StylePack` palette indices (`255` = transparent)."""
    height, width, _ = rgba.shape
    out = np.full((height, width), TRANSPARENT_INDEX, dtype=np.uint8)
    opaque_mask = rgba[:, :, 3] >= 128
    if not np.any(opaque_mask):
        return out

    candidates = _resolve_candidates(palette, include_emissive=include_emissive)
    pal_indices = np.array([c.index for c in candidates], dtype=np.uint8)
    pal_rgb = np.array([hex_to_rgb(c.hex) for c in candidates], dtype=np.uint8)
    pal_lab = _srgb_to_oklab(pal_rgb)

    if dither == "floyd-steinberg" and dither_strength > 0.0:
        return _quantize_floyd_steinberg(
            rgba,
            opaque_mask,
            candidates,
            pal_indices,
            pal_lab,
            dither_strength,
        )

    rgb_work = rgba[:, :, :3]
    if dither == "bayer4" and dither_strength > 0.0:
        bayer_tile = np.tile(_BAYER_4X4, (height // 4 + 1, width // 4 + 1))[:height, :width]
        offset = bayer_tile[:, :, None] * (dither_strength * 48.0)
        rgb_work = np.clip(rgb_work.astype(np.float64) + offset, 0, 255).astype(np.uint8)

    opaque_lab = _srgb_to_oklab(rgb_work[opaque_mask])
    # INVARIANT: Standard Björn Ottosson OKLab perceptual color space with float64 arithmetic
    # ensures deterministic cross-platform quantization without mixels or emissive bleed.
    diffs = opaque_lab[:, None, :] - pal_lab[None, :, :]
    sq_dist = np.sum(diffs * diffs, axis=2)
    nearest_pos = np.argmin(sq_dist, axis=1)
    out[opaque_mask] = pal_indices[nearest_pos]
    return out


def _trim_transparent_margins(
    rgba_img: Image.Image,
) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    """Auto-crop `rgba_img` to its opaque (`alpha >= 128`) bounding box."""
    alpha = np.asarray(rgba_img.getchannel("A"), dtype=np.uint8)
    ys, xs = np.nonzero(alpha >= 128)
    if len(xs) == 0:
        return rgba_img, None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return rgba_img.crop((x0, y0, x1 + 1, y1 + 1)), (x0, y0, x1, y1)


def _resolve_dither_params(
    dither: DitherMode,
    dither_strength: float | None,
) -> float:
    if dither not in ("none", "bayer4", "floyd-steinberg"):
        msg = f"Invalid dither mode {dither!r}; expected 'none', 'bayer4', or 'floyd-steinberg'"
        raise ValueError(msg)
    strength = (
        _DEFAULT_DITHER_STRENGTH[dither] if dither_strength is None else float(dither_strength)
    )
    if not (0.0 <= strength <= 1.0):
        msg = f"Invalid dither_strength {strength}; expected value in [0.0, 1.0]"
        raise ValueError(msg)
    return strength


def analyze_reference_image(
    path: Path | BinaryIO | Image.Image,
    style: StylePack,
    size: tuple[int, int] = (32, 32),
    *,
    trim: bool = False,
    include_emissive: bool = False,
    resample: ResampleMode = "auto",
    dither: DitherMode = "none",
    dither_strength: float | None = None,
    smooth: bool = False,
) -> ReferenceAnalysis:
    """Analyze a local reference image into proportions, palette histogram, and ASCII sketch."""
    target_w, target_h = size
    _validate_sketch_size(target_w, target_h)
    resolved_strength = _resolve_dither_params(dither, dither_strength)

    rgba_img = _open_reference_image(path)
    src_w, src_h = rgba_img.size
    if src_w < 1 or src_h < 1:
        msg = f"Reference image has invalid dimensions: {src_w}x{src_h}"
        raise ValueError(msg)

    trim_bbox: tuple[int, int, int, int] | None = None
    work_img = rgba_img
    if trim:
        work_img, trim_bbox = _trim_transparent_margins(rgba_img)

    eff_w, eff_h = work_img.size
    divisor = math.gcd(eff_w, eff_h)
    simplified_ratio = f"{eff_w // divisor}:{eff_h // divisor}"
    aspect_ratio = round(eff_w / eff_h, 4)

    resampled_rgba, resample_used = _resample_rgba(
        work_img,
        target_w,
        target_h,
        resample=resample,
    )
    if smooth:
        resampled_rgba = _bilateral_smooth_rgba(resampled_rgba)

    index_grid = _quantize_to_style(
        resampled_rgba,
        style.palette,
        include_emissive=include_emissive,
        dither=dither,
        dither_strength=resolved_strength,
    )

    by_index = {c.index: c for c in style.palette}
    unique_vals, counts = np.unique(index_grid, return_counts=True)

    raw_counts: list[tuple[int, int]] = [
        (int(val), int(cnt))
        for val, cnt in zip(unique_vals, counts, strict=True)
        if int(val) != TRANSPARENT_INDEX
    ]
    raw_counts.sort(key=lambda item: (-item[1], item[0]))
    opaque_total = sum(cnt for _, cnt in raw_counts)

    histogram: list[PaletteTokenCount] = []
    legend: dict[str, str] = {}
    char_by_index: dict[int, str] = {TRANSPARENT_INDEX: _TRANSPARENT_CHAR}

    for rank, (pal_idx, pixel_count) in enumerate(raw_counts):
        color = by_index[pal_idx]
        pct = (pixel_count / opaque_total * 100.0) if opaque_total > 0 else 0.0
        histogram.append(
            PaletteTokenCount(
                token=color.name,
                index=color.index,
                hex=color.hex,
                pixels=pixel_count,
                percentage=round(pct, 2),
            )
        )
        sym = _ASCII_SYMBOLS[rank] if rank < len(_ASCII_SYMBOLS) else "?"
        legend[sym] = color.name
        char_by_index[pal_idx] = sym

    sketch_rows = tuple("".join(char_by_index[int(idx)] for idx in row) for row in index_grid)
    ys, xs = np.nonzero(index_grid != TRANSPARENT_INDEX)
    opaque_bbox: tuple[int, int, int, int] | None = (
        (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) > 0 else None
    )

    return ReferenceAnalysis(
        source_width=src_w,
        source_height=src_h,
        aspect_ratio=aspect_ratio,
        simplified_ratio=simplified_ratio,
        target_width=target_w,
        target_height=target_h,
        style_id=style.id,
        histogram=tuple(histogram),
        legend=legend,
        ascii_sketch=sketch_rows,
        opaque_bbox=opaque_bbox,
        trim_bbox=trim_bbox,
        resample_mode=resample_used,
        dither_mode=dither,
    )


def emit_spr_snippet(analysis: ReferenceAnalysis, *, indent: str = "") -> str:
    """Format a clean Python `a.spr(...)` snippet from `analysis.ascii_sketch` and `legend`."""
    lines: list[str] = [f"{indent}grid = ("]
    for row in analysis.ascii_sketch:
        lines.append(f'{indent}    "{row}",')
    lines.append(f"{indent})")
    if analysis.legend:
        lines.append(f"{indent}color_map = {{")
        for sym, token in analysis.legend.items():
            lines.append(f"{indent}    {sym!r}: p.{token},")
        lines.append(f"{indent}}}")
    else:
        lines.append(f"{indent}color_map: dict[str, int] = {{}}")
    lines.append(f"{indent}a.spr(grid, 0, 0, color_map)")
    return "\n".join(lines)


def sanitize_asset_id(raw: str) -> str:
    """Normalize an arbitrary string into a valid snake_case asset identifier."""
    cleaned = _NON_IDENT_RE.sub("_", raw.strip()).strip("_").lower()
    if not cleaned:
        return "scaffold_asset"
    if cleaned[0].isdigit():
        return f"asset_{cleaned}"
    return cleaned


def _resolve_scaffold_tokens(
    analysis: ReferenceAnalysis,
    style: StylePack,
) -> tuple[str, str, str | None, str | None]:
    """Select `(outline, primary, secondary, emissive)` palette tokens for scaffolding."""
    by_index = {c.index: c for c in style.palette}
    by_name = {c.name: c for c in style.palette}

    outline_color = by_index.get(style.outline_index)
    outline_token = outline_color.name if outline_color is not None else style.palette[0].name

    surface_tokens: list[str] = []
    emissive_token: str | None = None
    for entry in analysis.histogram:
        color = by_name.get(entry.token)
        if color is None or color.name == outline_token:
            continue
        if "emissive" in color.flags:
            if emissive_token is None:
                emissive_token = color.name
            continue
        surface_tokens.append(color.name)

    if not surface_tokens:
        for color in style.palette:
            if color.name != outline_token and "emissive" not in color.flags:
                surface_tokens.append(color.name)
                if len(surface_tokens) >= 2:
                    break
    if not surface_tokens:
        surface_tokens.append(outline_token)

    primary_token = surface_tokens[0]
    secondary_token = surface_tokens[1] if len(surface_tokens) > 1 else None
    return outline_token, primary_token, secondary_token, emissive_token


def _resolve_plane_corners(
    analysis: ReferenceAnalysis,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute `(p0, p1, p2, anchor_bottom)` integer coordinates from `analysis`."""
    w = analysis.target_width
    h = analysis.target_height
    if analysis.opaque_bbox is not None:
        x0, y0, x1, y1 = analysis.opaque_bbox
    else:
        x0 = max(0, w // 4)
        y0 = max(0, h // 4)
        x1 = min(w - 1, max(x0, (3 * w) // 4 - 1))
        y1 = min(h - 1, max(y0, (3 * h) // 4 - 1))

    if x1 == x0 and w > 1:
        x1 = min(w - 1, x0 + 1) if x0 + 1 < w else x0 - 1
    if y1 == y0 and h > 1:
        y1 = min(h - 1, y0 + 1) if y0 + 1 < h else y0 - 1

    p0 = (x0, y0)
    p1 = (x1, y0)
    p2 = (x0, y1)
    cx = max(0, min(w - 1, (x0 + x1) // 2))
    cy = max(0, min(h - 1, y1))
    return p0, p1, p2, (cx, cy)


def scaffold_asset_from_analysis(
    analysis: ReferenceAnalysis,
    style: StylePack,
    *,
    asset_id: str,
    emit_spr: bool = False,
    kind: AssetKind = "sprite",
) -> str:
    """Generate a `Layer`/`Plane`/`StylePack`-tokenized `.asset.py` skeleton from `analysis`."""
    if kind not in ("sprite", "illustration"):
        msg = f"Invalid asset kind {kind!r}; expected 'sprite' or 'illustration'"
        raise ValueError(msg)
    norm_id = sanitize_asset_id(asset_id)
    palette_slug = style.id.replace("-", "_")
    palette_class = palette_stub_class_name(style.id)
    outline_tok, primary_tok, secondary_tok, emissive_tok = _resolve_scaffold_tokens(
        analysis, style
    )
    p0, p1, p2, (ax, ay) = _resolve_plane_corners(analysis)

    token_summary = (
        ", ".join(f"{e.token} ({e.percentage:.1f}%)" for e in analysis.histogram[:5])
        or "none (empty reference)"
    )

    header = (
        f'"""Scaffolded {norm_id} asset '
        f'({analysis.target_width}x{analysis.target_height}, {style.perspective})."""'
    )
    render_doc = (
        f'    """Render {norm_id} skeleton derived from reference ({analysis.simplified_ratio})."""'
    )
    spec_lines: list[str] = [
        "SPEC = AssetSpec(",
        f'    id="{norm_id}",',
        f'    style_id="{style.id}",',
        f'    perspective="{style.perspective}",',
        f"    width={analysis.target_width},",
        f"    height={analysis.target_height},",
        '    states=("idle",),',
        "    frames=1,",
        "    fps=4,",
    ]
    if kind == "illustration":
        spec_lines.append('    kind="illustration",')
    spec_lines.append(")")

    layer_open = (
        '    with a.layer("body"):'
        if kind == "illustration" and emit_spr
        else f'    with a.layer("body", outline=p.{outline_tok}):'
    )
    body_lines: list[str] = [
        header,
        "",
        "from __future__ import annotations",
        "",
        "from typing import TYPE_CHECKING",
        "",
        "from pixelforge import Asset, AssetSpec",
        "",
        "if TYPE_CHECKING:",
        f"    from styles.{palette_slug}_palette import {palette_class}",
        "",
        *spec_lines,
        "",
        "",
        f"def render(a: Asset[{palette_class}]) -> None:",
        render_doc,
        "    p = a.pal",
        f"    # Reference palette tokens: {token_summary}",
        layer_open,
    ]
    if emit_spr:
        body_lines.append(emit_spr_snippet(analysis, indent="        "))
    else:
        body_lines.extend(
            [
                f"        with a.plane(p0={p0!r}, p1={p1!r}, p2={p2!r}) as body_plane:",
                f"            body_plane.rect(0.0, 0.0, 1.0, 1.0, fill=p.{primary_tok})",
            ]
        )
        if secondary_tok is not None:
            body_lines.append(
                f"            body_plane.rect(0.2, 0.2, 0.6, 0.6, fill=p.{secondary_tok})"
            )
    if emissive_tok is not None and not emit_spr:
        cx = max(0, min(analysis.target_width - 1, (p0[0] + p1[0]) // 2))
        cy = max(0, min(analysis.target_height - 1, (p0[1] + p2[1]) // 2))
        body_lines.append(f"    a.put({cx}, {cy}, p.{emissive_tok})")
    body_lines.append(f'    a.anchor("mount_bottom", {ax}, {ay})')
    body_lines.append("")
    return "\n".join(body_lines)
