"""Shared drawing, scatter, recolor, and metadata helpers for `Asset` and `Layer`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pixelforge.core.font import draw_indexed_text, measure_bitmap_text
from pixelforge.core.iso import (
    IsoAnchor,
    IsoRampDirection,
    iso_arch_extrude,
    iso_box,
    iso_cone,
    iso_cylinder,
    iso_ramp,
    iso_tile,
)
from pixelforge.core.plane import IsoFace, Plane, Point2D
from pixelforge.core.surface import (
    DitherMask,
    DitherPattern,
    EdgeDirection,
    IndexedSurface,
    MirrorSource,
    MirrorYSource,
    RegionSpec,
    only_colors_mask,
)
from pixelforge.core.surface_maps import Normal3D
from pixelforge.core.types import (
    TRANSPARENT_INDEX,
    AlignSpec,
    AnchorPoint,
    BitmapFontPreset,
    HitboxRect,
    LightingAngle,
)

ScatterMask = Literal["all", "opaque", "transparent"]
SelOutSpec = int | tuple[int, int] | tuple[int, int, int]
AnchorAlign = Literal["center", "bottom-center", "top-left"]


def _resolve_aligned_origin(
    x: int | float,
    y: int | float,
    w: int | float,
    h: int | float,
    align: AlignSpec | None,
) -> tuple[float, float]:
    if align is None:
        return (float(x), float(y))
    ax, ay = (align, align) if isinstance(align, str) else align
    ox = float(x)
    oy = float(y)
    if ax == "center":
        ox -= float(w) * 0.5
    elif ax == "max":
        ox -= float(w)
    elif ax != "min":
        msg = f"Unsupported align mode: {ax!r}"
        raise ValueError(msg)
    if ay == "center":
        oy -= float(h) * 0.5
    elif ay == "max":
        oy -= float(h)
    elif ay != "min":
        msg = f"Unsupported align mode: {ay!r}"
        raise ValueError(msg)
    return (ox, oy)


class DrawingMixin:
    """Shared drawing, scatter, recolor, and metadata helpers for `Asset` and `Layer`."""

    @property
    def surface(self) -> IndexedSurface:
        raise NotImplementedError

    @property
    def last_bounds(self) -> tuple[int, int, int, int] | None:
        """Bounding box `(x, y, w, h)` of the last modified region on the active surface."""
        return self.surface.last_bounds

    @property
    def last_mask(self) -> NDArray[np.bool_] | None:
        """Full boolean mask of the last modified region on the active surface."""
        return self.surface.last_mask

    def _next_rng(self) -> float:
        raise NotImplementedError

    def _emit_anchor(
        self,
        name: str,
        x: int | float,
        y: int | float,
        *,
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> AnchorPoint:
        raise NotImplementedError

    def _emit_hitbox(
        self,
        name: str,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        *,
        kind: str | None = None,
    ) -> HitboxRect:
        raise NotImplementedError

    def _resolve_pal_index(self, token_or_idx: str | int) -> int:
        raise NotImplementedError

    def _resolve_pal_ramp(self, ramp: str | Sequence[int]) -> tuple[int, ...]:
        raise NotImplementedError

    def _default_lighting_angle(self) -> LightingAngle:
        return "top-left"

    def _default_outline_index(self) -> int | None:
        return None

    def _make_plane(
        self,
        p0: Point2D,
        p1: Point2D,
        p2: Point2D,
        *,
        normal: Normal3D | None = None,
    ) -> Plane:
        return Plane(self.surface, p0, p1, p2, self._emit_anchor, normal=normal)

    def plane(
        self,
        p0: Point2D,
        p1: Point2D,
        p2: Point2D,
        *,
        normal: Normal3D | None = None,
    ) -> Plane:
        """Open a normalized `(u, v)` affine `Plane` context onto the active surface."""
        return self._make_plane(p0, p1, p2, normal=normal)

    def iso_plane(
        self,
        origin: Point2D,
        *,
        face: IsoFace = "top",
        w: int | float = 16,
        d: int | float | None = None,
        h: int | float = 16,
    ) -> Plane:
        """Open a native 2:1 isometric `Plane` for `"top"`, `"left"`, or `"right"` faces."""
        return Plane.iso(
            self.surface,
            origin,
            face=face,
            w=w,
            d=d,
            h=h,
            emit_anchor=self._emit_anchor,
        )

    def put(self, x: int | float, y: int | float, color: int) -> None:
        """Write a single integer-grid pixel (1px surgical escape hatch)."""
        self.surface.put(x, y, color)

    def erase(self, x: int | float, y: int | float) -> None:
        """Erase a single integer-grid pixel back to `TRANSPARENT_INDEX`."""
        self.surface.erase(x, y)

    def get(self, x: int | float, y: int | float) -> int:
        """Read palette index at `(x, y)` or `TRANSPARENT_INDEX` when out of bounds."""
        return self.surface.get(x, y)

    def clear(self, color: int = TRANSPARENT_INDEX) -> None:
        """Fill the active surface with `color`."""
        self.surface.clear(color)

    def rect(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        color: int,
        *,
        fill: bool = True,
        align: AlignSpec | None = None,
    ) -> None:
        """Draw an axis-aligned rectangle onto the active surface."""
        ox, oy = _resolve_aligned_origin(x, y, w, h, align)
        self.surface.rect(ox, oy, w, h, color, fill=fill)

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
        align: AlignSpec | None = None,
    ) -> None:
        """Draw a pixel-crisp rounded rectangle onto the active surface."""
        ox, oy = _resolve_aligned_origin(x, y, w, h, align)
        self.surface.rounded_rect(ox, oy, w, h, radius, color, fill=fill)

    def line(
        self,
        x0: int | float,
        y0: int | float,
        x1: int | float,
        y1: int | float,
        color: int,
    ) -> None:
        """Draw an integer Bresenham line onto the active surface."""
        self.surface.line(x0, y0, x1, y1, color)

    def circle(
        self,
        cx: int | float,
        cy: int | float,
        radius: int,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw an integer midpoint circle onto the active surface."""
        self.surface.circle(cx, cy, radius, color, fill=fill)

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
        """Draw an integer midpoint ellipse onto the active surface."""
        self.surface.ellipse(cx, cy, rx, ry, color, fill=fill)

    def polygon(
        self,
        points: Sequence[Point2D],
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a polygon onto the active surface."""
        self.surface.polygon(points, color, fill=fill)

    def quad(
        self,
        p0: Point2D,
        p1: Point2D,
        p2: Point2D,
        p3: Point2D,
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw a quadrilateral onto the active surface."""
        self.surface.quad(p0, p1, p2, p3, color, fill=fill)

    def bezier(
        self,
        points: Sequence[Point2D],
        color: int,
        *,
        steps: int | None = None,
    ) -> None:
        """Draw a crisp 1px quadratic/cubic (or N-point) Bezier curve onto the active surface."""
        self.surface.bezier(points, color, steps=steps)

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
        """Draw a crisp 1px circular or elliptical arc onto the active surface."""
        self.surface.arc(cx, cy, radius, start_deg, end_deg, color, rx=rx, ry=ry)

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
        """Draw a filled or 1px-stroked capsule onto the active surface."""
        self.surface.capsule(x0, y0, x1, y1, radius, color, fill=fill)

    def dilate(self, radius: int = 1, color: int | None = None) -> int:
        """Morphologically expand opaque pixels by `radius` and return newly filled count."""
        return self.surface.dilate(radius, color=color)

    def erode(self, radius: int = 1) -> int:
        """Morphologically shrink opaque pixels by `radius` and return cleared count."""
        return self.surface.erode(radius)

    def sweep(
        self,
        points: Sequence[Point2D],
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
        self.surface.sweep(
            points,
            radius,
            color,
            bezier=bezier,
            steps=steps,
            shade=shade,
            highlight=highlight,
            outline=outline,
        )

    def cleanup_jaggies(
        self,
        *,
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
    ) -> int:
        """Remove redundant 1px L-corner jaggy pixels on the active surface."""
        return self.surface.cleanup_jaggies(bounds=bounds, only_colors=only_colors)

    def fill(self, x: int | float, y: int | float, color: int) -> None:
        """Scanline 4-connected flood fill on the active surface."""
        self.surface.fill(x, y, color)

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
        """Apply ordered Bayer 2x2/4x4 or checker dithering onto the active surface."""
        self.surface.dither(
            x,
            y,
            w,
            h,
            color_a,
            color_b,
            pattern=pattern,
            ratio=ratio,
            mask=mask,
            region=region,
            only_colors=only_colors,
        )

    def spr(
        self,
        grid: Sequence[str],
        x: int | float,
        y: int | float,
        color_map: Mapping[str, int],
        *,
        align: AlignSpec | None = None,
    ) -> None:
        """Stamp an ASCII sprite grid onto the active surface."""
        if align is not None:
            sh = len(grid)
            sw = max((len(row) for row in grid), default=0)
            ox, oy = _resolve_aligned_origin(x, y, sw, sh, align)
        else:
            ox, oy = float(x), float(y)
        self.surface.spr(grid, ox, oy, color_map)

    def locations(self, *pts: Point2D) -> tuple[tuple[int, int], ...]:
        """Return deterministic integer `(x, y)` coordinates from explicit points."""
        return tuple((round(pt[0]), round(pt[1])) for pt in pts)

    def grid_locations(
        self,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        *,
        cols: int,
        rows: int,
        center: bool = True,
    ) -> tuple[tuple[int, int], ...]:
        """Return deterministic `(x, y)` grid sample points inside `(x, y, w, h)`."""
        if cols <= 0 or rows <= 0:
            return ()
        fx = float(x)
        fy = float(y)
        fw = float(w)
        fh = float(h)
        pts: list[tuple[int, int]] = []
        for r in range(rows):
            ry_off = (r + 0.5) if center else float(r)
            py = round(fy + ry_off * fh / rows)
            for c in range(cols):
                cx_off = (c + 0.5) if center else float(c)
                px = round(fx + cx_off * fw / cols)
                pts.append((px, py))
        return tuple(pts)

    def polar_locations(
        self,
        cx: int | float,
        cy: int | float,
        radius: int | float,
        count: int,
        *,
        start_deg: float = 0.0,
        end_deg: float = 360.0,
        ry: int | float | None = None,
        endpoint: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        """Return deterministic `(x, y)` points along a circle or `2:1` iso ellipse."""
        if count <= 0:
            return ()
        rx_val = float(radius)
        ry_val = float(ry) if ry is not None else rx_val
        denom = max(1, count - 1) if endpoint else count
        pts: list[tuple[int, int]] = []
        for i in range(count):
            deg = start_deg + (end_deg - start_deg) * (i / denom)
            rad = math.radians(deg)
            px = round(float(cx) + rx_val * math.cos(rad))
            py = round(float(cy) + ry_val * math.sin(rad))
            pts.append((px, py))
        return tuple(pts)

    def mirror_x(self, source: MirrorSource = "left") -> None:
        """Mirror one horizontal half of the active surface onto the other."""
        self.surface.mirror_x(source)

    def mirror_y(self, source: MirrorYSource = "top") -> None:
        """Mirror one vertical half of the active surface onto the other."""
        self.surface.mirror_y(source)

    def flip_x(self) -> None:
        """Flip the active surface horizontally."""
        self.surface.flip_x()

    def flip_y(self) -> None:
        """Flip the active surface vertically."""
        self.surface.flip_y()

    def auto_outline(self, outline_color: int) -> None:
        """Add a 1px 4-connected outline onto transparent border pixels."""
        self.surface.auto_outline(outline_color)

    def sel_out(
        self,
        top_color: int,
        bottom_color: int | None = None,
        *,
        side_color: int | None = None,
    ) -> None:
        """Apply directional selective outlining around opaque pixels."""
        self.surface.sel_out(top_color, bottom_color, side_color=side_color)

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
        self.surface.selective_outline(
            outer_color,
            inner_color,
            bounds=bounds,
            ignore_colors=ignore_colors,
            region=region,
        )

    def edge_mask(
        self,
        top_color: int | None = None,
        bottom_color: int | None = None,
    ) -> None:
        """Recolor top/bottom exposed opaque edge pixels for bevels and rims."""
        self.surface.edge_mask(top_color, bottom_color)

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
        return self.surface.edge_filter(
            direction,
            color,
            bounds=bounds,
            only_colors=only_colors,
            region=region,
        )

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
        return self.surface.rim_light(
            color,
            direction=direction,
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
        ramp: str | Sequence[int],
        *,
        thickness: int = 1,
        lighting_angle: LightingAngle | None = None,
        recessed: bool = False,
        outline: int | None = None,
        align: AlignSpec | None = None,
    ) -> None:
        """Draw a filled rectangle with directional bevel highlights and shadows from `ramp`."""
        resolved_ramp = self._resolve_pal_ramp(ramp)
        angle = self._default_lighting_angle() if lighting_angle is None else lighting_angle
        ox, oy = _resolve_aligned_origin(x, y, w, h, align)
        self.surface.bevel_rect(
            ox,
            oy,
            w,
            h,
            resolved_ramp,
            thickness=thickness,
            lighting_angle=angle,
            recessed=recessed,
            outline=outline,
        )

    def shade_volume(
        self,
        ramp: str | Sequence[int],
        *,
        lighting_angle: LightingAngle | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
        dither: bool = False,
        preserve_outline: bool = True,
        outline_color: int | None = None,
        region: RegionSpec = "all",
    ) -> int:
        """Directionally shade opaque pixels across `ramp` (dark-to-light) by `lighting_angle`."""
        resolved_ramp = self._resolve_pal_ramp(ramp)
        angle = self._default_lighting_angle() if lighting_angle is None else lighting_angle
        resolved_outline = self._default_outline_index() if outline_color is None else outline_color
        return self.surface.shade_volume(
            resolved_ramp,
            lighting_angle=angle,
            bounds=bounds,
            only_colors=only_colors,
            dither=dither,
            preserve_outline=preserve_outline,
            outline_color=resolved_outline,
            region=region,
        )

    def text(
        self,
        text: str,
        x: int | float,
        y: int | float,
        color: int,
        *,
        font: BitmapFontPreset = "4x6",
        scale: int = 1,
        shadow: int | None = None,
        outline: int | None = None,
        letter_spacing: int | None = None,
        line_height: int | None = None,
        proportional: bool = False,
        tabular_digits: bool = True,
        align: AlignSpec | None = None,
    ) -> None:
        """Render crisp 1x bitmap text onto the active surface using palette indices."""
        if align is not None:
            mw, mh = measure_bitmap_text(
                text,
                font=font,
                scale=scale,
                letter_spacing=letter_spacing,
                line_height=line_height,
                proportional=proportional,
                tabular_digits=tabular_digits,
            )
            ox, oy = _resolve_aligned_origin(x, y, mw, mh, align)
        else:
            ox, oy = float(x), float(y)
        draw_indexed_text(
            self.surface,
            text,
            round(ox),
            round(oy),
            color,
            font=font,
            scale=scale,
            shadow=shadow,
            outline=outline,
            letter_spacing=letter_spacing,
            line_height=line_height,
            proportional=proportional,
            tabular_digits=tabular_digits,
        )

    def iso_tile(
        self,
        cx: int | float,
        cy: int | float,
        width: int,
        color: int,
        *,
        height: int | None = None,
        fill: bool = True,
        outline: int | None = None,
    ) -> None:
        """Draw a 2:1 isometric diamond tile onto the active surface."""
        iso_tile(self.surface, cx, cy, width, color, height=height, fill=fill, outline=outline)

    def iso_box(
        self,
        x: int | float,
        y: int | float,
        w: int,
        d: int,
        h: int,
        *,
        top: int,
        left: int,
        right: int,
        outline: int | None = None,
        highlight: int | None = None,
        anchor: IsoAnchor = "top",
    ) -> None:
        """Draw a 2:1 isometric 3-face box onto the active surface."""
        iso_box(
            self.surface,
            x,
            y,
            w,
            d,
            h,
            top=top,
            left=left,
            right=right,
            outline=outline,
            highlight=highlight,
            anchor=anchor,
        )

    def iso_cylinder(
        self,
        cx: int | float,
        cy: int | float,
        radius: int,
        h: int,
        *,
        top: int,
        side: int,
        shade: int | None = None,
        ry: int | None = None,
        outline: int | None = None,
        highlight: int | None = None,
        anchor: IsoAnchor = "top",
    ) -> None:
        """Draw a 2:1 isometric vertical cylinder onto the active surface."""
        iso_cylinder(
            self.surface,
            cx,
            cy,
            radius,
            h,
            top=top,
            side=side,
            shade=shade,
            ry=ry,
            outline=outline,
            highlight=highlight,
            anchor=anchor,
        )

    def iso_cone(
        self,
        cx: int | float,
        cy: int | float,
        radius: int,
        h: int,
        *,
        side: int,
        shade: int | None = None,
        highlight: int | None = None,
        top_radius: int = 0,
        top: int | None = None,
        ry: int | None = None,
        outline: int | None = None,
        anchor: IsoAnchor = "bottom",
    ) -> None:
        """Draw a 2:1 isometric cone or truncated frustum onto the active surface."""
        iso_cone(
            self.surface,
            cx,
            cy,
            radius,
            h,
            side=side,
            shade=shade,
            highlight=highlight,
            top_radius=top_radius,
            top=top,
            ry=ry,
            outline=outline,
            anchor=anchor,
        )

    def iso_arch_extrude(
        self,
        cx: int | float,
        cy: int | float,
        span: int,
        depth: int,
        h: int,
        *,
        axis: Literal["left", "right"] = "right",
        arch_color: int,
        side_color: int,
        shade: int | None = None,
        highlight: int | None = None,
        thickness: int = 0,
        outline: int | None = None,
    ) -> None:
        """Draw a 2:1 isometric extruded curved arch or barrel vault onto the active surface."""
        iso_arch_extrude(
            self.surface,
            cx,
            cy,
            span,
            depth,
            h,
            axis=axis,
            arch_color=arch_color,
            side_color=side_color,
            shade=shade,
            highlight=highlight,
            thickness=thickness,
            outline=outline,
        )

    def iso_ramp(
        self,
        x: int | float,
        y: int | float,
        w: int,
        d: int,
        h: int,
        *,
        slope: int,
        left: int,
        right: int,
        direction: IsoRampDirection = "right",
        outline: int | None = None,
        highlight: int | None = None,
        anchor: IsoAnchor = "top",
    ) -> None:
        """Draw a 2:1 isometric sloped wedge/ramp prism onto the active surface."""
        iso_ramp(
            self.surface,
            x,
            y,
            w,
            d,
            h,
            slope=slope,
            left=left,
            right=right,
            direction=direction,
            outline=outline,
            highlight=highlight,
            anchor=anchor,
        )

    def scatter(
        self,
        count: int,
        colors: Sequence[int] | int,
        *,
        mask: ScatterMask = "opaque",
        bounds: tuple[int, int, int, int] | None = None,
        only_colors: Sequence[int] | None = None,
        region: RegionSpec = "all",
    ) -> int:
        """Deterministically place `count` pixels onto masked coordinates using `rng`."""
        if count <= 0:
            return 0
        palette_choices = (
            (int(colors),) if isinstance(colors, int) else tuple(int(c) for c in colors)
        )
        if not palette_choices:
            msg = "scatter requires at least one color"
            raise ValueError(msg)

        surf = self.surface
        if bounds is None:
            x0, y0, x1, y1 = 0, 0, surf.width, surf.height
        else:
            bx, by, bw, bh = bounds
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(surf.width, int(bx) + int(bw))
            y1 = min(surf.height, int(by) + int(bh))
        if x0 >= x1 or y0 >= y1:
            return 0

        patch = surf.data[y0:y1, x0:x1]
        if mask == "opaque":
            eligible = patch != TRANSPARENT_INDEX
        elif mask == "transparent":
            eligible = patch == TRANSPARENT_INDEX
        elif mask == "all":
            eligible = np.ones_like(patch, dtype=bool)
        else:
            msg = f"Unsupported scatter mask: {mask!r}"
            raise ValueError(msg)

        if region == "last":
            last_full = surf.last_mask
            if last_full is None:
                return 0
            eligible &= last_full[y0:y1, x0:x1]
        elif region != "all":
            msg = f"Unsupported region selector: {region!r}"
            raise ValueError(msg)

        if only_colors is not None:
            eligible &= only_colors_mask(patch, only_colors)

        coords = np.argwhere(eligible)
        total = len(coords)
        if total == 0:
            return 0

        picks = min(int(count), total)
        indices = list(range(total))
        # INVARIANT: Partial Fisher-Yates driven solely by the asset's mulberry32 stream
        # guarantees exact `count` placement and bit-determinism without numpy.random.
        for i in range(picks):
            j = i + int(self._next_rng() * (total - i))
            indices[i], indices[j] = indices[j], indices[i]
            ry, rx = int(coords[indices[i], 0]), int(coords[indices[i], 1])
            color = palette_choices[int(self._next_rng() * len(palette_choices))]
            px, py = x0 + rx, y0 + ry
            surf.data[py, px] = color
            if surf.maps is not None:
                surf.maps.write_pixel(px, py, erase=(color == TRANSPARENT_INDEX))
        return picks

    def recolor(self, mapping: Mapping[str | int, str | int]) -> None:
        """Atomically remap palette indices on the active surface without swap collisions."""
        if not mapping:
            return
        surf = self.surface
        resolved_pairs = [
            (self._resolve_pal_index(src), self._resolve_pal_index(dst))
            for src, dst in mapping.items()
        ]
        snapshot = surf.data.copy()
        for src_idx, dst_idx in resolved_pairs:
            surf.data[snapshot == src_idx] = dst_idx

    def anchor(
        self,
        name: str,
        x: int | float,
        y: int | float,
        *,
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> AnchorPoint:
        """Register a named `AnchorPoint` automatically shifted by active layer offsets."""
        return self._emit_anchor(name, x, y, kind=kind, dir=dir)

    def anchor_slots(
        self,
        prefix: str,
        points: Sequence[Point2D],
        *,
        start: int = 0,
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> tuple[AnchorPoint, ...]:
        """Register sequential scene slot anchors (e.g. `hw_slot_0..N`)."""
        return tuple(
            self._emit_anchor(f"{prefix}{start + idx}", pt[0], pt[1], kind=kind, dir=dir)
            for idx, pt in enumerate(points)
        )

    def hitbox(
        self,
        name: str,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        *,
        kind: str | None = None,
    ) -> HitboxRect:
        """Register a named `HitboxRect` automatically shifted by active layer offsets."""
        return self._emit_hitbox(name, x, y, w, h, kind=kind)

    def anchor_hitbox(
        self,
        name: str,
        x: int | float,
        y: int | float,
        w: int | float,
        h: int | float,
        *,
        anchor_at: AnchorAlign = "bottom-center",
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> tuple[AnchorPoint, HitboxRect]:
        """Register a coupled `HitboxRect` and `AnchorPoint` from one geometry block."""
        hb = self._emit_hitbox(name, x, y, w, h, kind=kind)
        ix = round(x)
        iy = round(y)
        iw = round(w)
        ih = round(h)
        if anchor_at == "bottom-center":
            ax, ay = ix + (iw // 2), iy + ih
        elif anchor_at == "center":
            ax, ay = ix + (iw // 2), iy + (ih // 2)
        elif anchor_at == "top-left":
            ax, ay = ix, iy
        else:
            msg = f"Unsupported anchor_at alignment: {anchor_at!r}"
            raise ValueError(msg)
        pt = self._emit_anchor(name, ax, ay, kind=kind, dir=dir)
        return (pt, hb)
