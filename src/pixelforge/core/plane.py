"""Affine normalized `(u, v)` plane context manager for angled and isometric geometry."""

from __future__ import annotations

import math
from contextlib import nullcontext
from types import TracebackType
from typing import Literal, Protocol, Self

from pixelforge.core.surface import (
    DitherMask,
    DitherPattern,
    IndexedSurface,
    compute_dither_selection,
)
from pixelforge.core.surface_maps import (
    NORMAL_FRONT_DOWN,
    NORMAL_ISO_LEFT,
    NORMAL_ISO_RIGHT,
    NORMAL_ISO_TOP,
    Normal3D,
    infer_plane_normal,
    normalize_normal,
)
from pixelforge.core.types import TRANSPARENT_INDEX, AnchorPoint

Point2D = tuple[int | float, int | float]
GridMode = Literal["cells", "lines"]
IsoFace = Literal["top", "left", "right"]


class AnchorEmitter(Protocol):
    """Callback protocol for registering a projected `AnchorPoint`."""

    def __call__(
        self,
        name: str,
        x: int,
        y: int,
        *,
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> AnchorPoint: ...


class Plane:
    """Affine `(u, v)` coordinate plane bound to an `IndexedSurface` and anchor emitter."""

    _surface: IndexedSurface
    _p0: tuple[float, float]
    _u_vec: tuple[float, float]
    _v_vec: tuple[float, float]
    _emit_anchor: AnchorEmitter
    _normal: Normal3D

    def __init__(
        self,
        surface: IndexedSurface,
        p0: Point2D,
        p1: Point2D,
        p2: Point2D,
        emit_anchor: AnchorEmitter,
        *,
        normal: Normal3D | None = None,
    ) -> None:
        self._surface = surface
        self._p0 = (float(p0[0]), float(p0[1]))
        self._u_vec = (float(p1[0]) - self._p0[0], float(p1[1]) - self._p0[1])
        self._v_vec = (float(p2[0]) - self._p0[0], float(p2[1]) - self._p0[1])
        self._emit_anchor = emit_anchor
        self._normal = (
            normalize_normal(*normal)
            if normal is not None
            else infer_plane_normal(self._u_vec, self._v_vec)
        )

    @classmethod
    def iso(
        cls,
        surface: IndexedSurface,
        origin: Point2D,
        *,
        face: IsoFace = "top",
        w: int | float = 16,
        d: int | float | None = None,
        h: int | float = 16,
        emit_anchor: AnchorEmitter,
    ) -> Self:
        """Construct a 2:1 isometric `Plane` for `"top"`, `"left"`, or `"right"` faces."""
        ox, oy = float(origin[0]), float(origin[1])
        d_val = float(w if d is None else d)
        w_val = float(w)
        h_val = float(h)
        if face == "top":
            p1: Point2D = (ox + w_val, oy + w_val * 0.5)
            p2: Point2D = (ox - d_val, oy + d_val * 0.5)
            normal = NORMAL_ISO_TOP
        elif face == "left":
            p1 = (ox + w_val, oy + w_val * 0.5)
            p2 = (ox, oy + h_val)
            normal = NORMAL_ISO_LEFT
        elif face == "right":
            p1 = (ox + d_val, oy - d_val * 0.5)
            p2 = (ox, oy + h_val)
            normal = NORMAL_ISO_RIGHT
        else:
            msg = f"Unsupported iso face: {face!r}"
            raise ValueError(msg)
        return cls(surface, (ox, oy), p1, p2, emit_anchor, normal=normal)

    def subplane(self, u: float, v: float, w: float, h: float) -> Plane:
        """Return a child `Plane` spanning normalized `(u, v, w, h)` of this plane."""
        np0 = (
            self._p0[0] + u * self._u_vec[0] + v * self._v_vec[0],
            self._p0[1] + u * self._u_vec[1] + v * self._v_vec[1],
        )
        np1 = (np0[0] + w * self._u_vec[0], np0[1] + w * self._u_vec[1])
        np2 = (np0[0] + h * self._v_vec[0], np0[1] + h * self._v_vec[1])
        return Plane(self._surface, np0, np1, np2, self._emit_anchor, normal=self._normal)

    def offset(self, du: float = 0.0, dv: float = 0.0, dz: int | float = 0) -> Plane:
        """Return a translated `Plane` shifted by `(du, dv)` and raised by `dz` screen pixels."""
        np0 = (
            self._p0[0] + du * self._u_vec[0] + dv * self._v_vec[0],
            self._p0[1] + du * self._u_vec[1] + dv * self._v_vec[1] - float(dz),
        )
        np1 = (np0[0] + self._u_vec[0], np0[1] + self._u_vec[1])
        np2 = (np0[0] + self._v_vec[0], np0[1] + self._v_vec[1])
        return Plane(self._surface, np0, np1, np2, self._emit_anchor, normal=self._normal)

    def mirror_u(self) -> Plane:
        """Return a `Plane` with its `u` axis reversed (`u' = 1 - u`)."""
        np0 = (self._p0[0] + self._u_vec[0], self._p0[1] + self._u_vec[1])
        np1 = self._p0
        np2 = (np0[0] + self._v_vec[0], np0[1] + self._v_vec[1])
        return Plane(self._surface, np0, np1, np2, self._emit_anchor, normal=self._normal)

    def mirror_v(self) -> Plane:
        """Return a `Plane` with its `v` axis reversed (`v' = 1 - v`)."""
        np0 = (self._p0[0] + self._v_vec[0], self._p0[1] + self._v_vec[1])
        np1 = (np0[0] + self._u_vec[0], np0[1] + self._u_vec[1])
        np2 = self._p0
        return Plane(self._surface, np0, np1, np2, self._emit_anchor, normal=self._normal)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    def project(self, u: float, v: float) -> tuple[int, int]:
        """Project normalized `(u, v)` coordinates onto integer surface `(x, y)`."""
        px = self._p0[0] + u * self._u_vec[0] + v * self._v_vec[0]
        py = self._p0[1] + u * self._u_vec[1] + v * self._v_vec[1]
        return (round(px), round(py))

    def _rect_corners(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
        c00 = self.project(u, v)
        c10 = self.project(u + w, v)
        c11 = self.project(u + w, v + h)
        c01 = self.project(u, v + h)
        return (c00, c10, c11, c01)

    def extrude_y(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
        depth: int,
        color: int,
        *,
        side_left: int | None = None,
        side_right: int | None = None,
    ) -> None:
        """Extrude the downward-facing edges of a `(u, v, w, h)` quad by `depth` pixels."""
        d = int(depth)
        if d <= 0:
            return
        corners = self._rect_corners(u, v, w, h)
        # Compute signed area so outward normals work regardless of plane handedness.
        area2 = 0
        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            area2 += (ax * by) - (bx * ay)
        cw_sign = 1 if area2 >= 0 else -1

        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            # INVARIANT: In screen coords (+X right, +Y down), CW winding has interior to
            # the right of edge (dx, dy), so the outward normal is (dy, -dx) * cw_sign.
            nx = (by - ay) * cw_sign
            ny = -(bx - ax) * cw_sign
            if ny <= 0:
                continue
            edge_color = color
            side_normal = NORMAL_FRONT_DOWN
            if nx < 0:
                side_normal = NORMAL_ISO_LEFT
                if side_left is not None:
                    edge_color = side_left
            elif nx > 0:
                side_normal = NORMAL_ISO_RIGHT
                if side_right is not None:
                    edge_color = side_right
            maps = self._surface.maps
            if maps is not None:
                slope = (by - ay) / (bx - ax) if bx != ax else 0.0
                c_val = float(d) + float(ay) - slope * float(ax)
                with (
                    maps.normal_scope(side_normal),
                    maps.height_plane_scope(slope, -1.0, c_val, 0.0, float(d)),
                ):
                    self._surface.quad(
                        (ax, ay),
                        (bx, by),
                        (bx, by + d),
                        (ax, ay + d),
                        edge_color,
                    )
            else:
                self._surface.quad(
                    (ax, ay),
                    (bx, by),
                    (bx, by + d),
                    (ax, ay + d),
                    edge_color,
                )

    def rect(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
        fill: int | None = None,
        *,
        outline: int | None = None,
        bevel: tuple[int, int] | None = None,
        extrude_y: int = 0,
        side: int | None = None,
        side_left: int | None = None,
        side_right: int | None = None,
    ) -> None:
        """Draw a projected `(u, v, w, h)` quad with optional extrusion, bevel, and outline."""
        c00, c10, c11, c01 = self._rect_corners(u, v, w, h)

        if extrude_y > 0:
            base_side = side if side is not None else fill
            if base_side is not None:
                self.extrude_y(
                    u,
                    v,
                    w,
                    h,
                    extrude_y,
                    base_side,
                    side_left=side_left,
                    side_right=side_right,
                )

        maps = self._surface.maps
        top_height_ctx = (
            maps.height_scope(float(extrude_y))
            if maps is not None and extrude_y > 0
            else nullcontext()
        )
        normal_ctx = maps.normal_scope(self._normal) if maps is not None else nullcontext()
        with normal_ctx, top_height_ctx:
            if fill is not None:
                self._surface.quad(c00, c10, c11, c01, fill, fill=True)

            if bevel is not None:
                hi_color, lo_color = bevel
                self._surface.line(c01[0], c01[1], c11[0], c11[1], lo_color)
                self._surface.line(c10[0], c10[1], c11[0], c11[1], lo_color)
                self._surface.line(c00[0], c00[1], c10[0], c10[1], hi_color)
                self._surface.line(c00[0], c00[1], c01[0], c01[1], hi_color)

            if outline is not None:
                self._surface.quad(c00, c10, c11, c01, outline, fill=False)

    def grid(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
        *,
        cols: int,
        rows: int,
        color: int,
        cell_fill: float = 0.65,
        mode: GridMode = "cells",
        bg: int | None = None,
    ) -> None:
        """Draw a projected `cols x rows` cell grid (default) or divider line grid."""
        if cols <= 0 or rows <= 0:
            return
        if bg is not None:
            self.rect(u, v, w, h, fill=bg)

        if mode == "lines":
            for c in range(cols + 1):
                uc = u + (c / cols) * w
                self.line(uc, v, uc, v + h, color)
            for r in range(rows + 1):
                vr = v + (r / rows) * h
                self.line(u, vr, u + w, vr, color)
            return

        if mode != "cells":
            msg = f"Unsupported grid mode: {mode!r}"
            raise ValueError(msg)

        ratio = max(0.1, min(1.0, float(cell_fill)))
        du = w / cols
        dv = h / rows
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            for r in range(rows):
                v0 = v + r * dv
                v1 = v0 + dv * ratio
                for c in range(cols):
                    u0 = u + c * du
                    u1 = u0 + du * ratio
                    c00, c10, c11, c01 = self._rect_corners(u0, v0, u1 - u0, v1 - v0)
                    self._surface.quad(c00, c10, c11, c01, color, fill=True)

    def line(self, u0: float, v0: float, u1: float, v1: float, color: int) -> None:
        """Draw a projected Bresenham line between `(u0, v0)` and `(u1, v1)`."""
        x0, y0 = self.project(u0, v0)
        x1, y1 = self.project(u1, v1)
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            self._surface.line(x0, y0, x1, y1, color)

    def dot(
        self,
        u: float,
        v: float,
        color: int,
        *,
        radius: int = 0,
        anchor: str | None = None,
    ) -> None:
        """Draw a projected 1px dot (or filled circle when `radius > 0`) and optional anchor."""
        px, py = self.project(u, v)
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            if radius <= 0:
                self._surface.put(px, py, color)
            else:
                self._surface.circle(px, py, radius, color, fill=True)
        if anchor is not None:
            self._emit_anchor(anchor, px, py)

    def quad(
        self,
        uv0: tuple[float, float],
        uv1: tuple[float, float],
        uv2: tuple[float, float],
        uv3: tuple[float, float],
        color: int,
        *,
        fill: bool = True,
    ) -> None:
        """Draw an arbitrary projected quadrilateral from four `(u, v)` vertices."""
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            self._surface.quad(
                self.project(uv0[0], uv0[1]),
                self.project(uv1[0], uv1[1]),
                self.project(uv2[0], uv2[1]),
                self.project(uv3[0], uv3[1]),
                color,
                fill=fill,
            )

    def put(self, u: float, v: float, color: int) -> None:
        """Write a single pixel at projected `(u, v)`."""
        px, py = self.project(u, v)
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            self._surface.put(px, py, color)

    def dither(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
        color_a: int | None,
        color_b: int | None,
        *,
        pattern: DitherPattern = "bayer4",
        ratio: float = 0.5,
        mask: DitherMask = "opaque",
    ) -> None:
        """Apply ordered dithering clipped to the projected `(u, v, w, h)` quadrilateral."""
        corners = self._rect_corners(u, v, w, h)
        x0 = max(0, min(pt[0] for pt in corners))
        y0 = max(0, min(pt[1] for pt in corners))
        x1 = min(self._surface.width, max(pt[0] for pt in corners) + 1)
        y1 = min(self._surface.height, max(pt[1] for pt in corners) + 1)
        if x0 >= x1 or y0 >= y1:
            return

        quad_mask_surf = IndexedSurface(x1 - x0, y1 - y0)
        shifted = tuple((px - x0, py - y0) for px, py in corners)
        quad_mask_surf.polygon(shifted, 0, fill=True)
        in_quad = quad_mask_surf.data != TRANSPARENT_INDEX

        region = self._surface.data[y0:y1, x0:x1]
        active = in_quad & (region != TRANSPARENT_INDEX) if mask == "opaque" else in_quad
        select_b = compute_dither_selection(x0, y0, x1, y1, pattern=pattern, ratio=ratio)
        maps = self._surface.maps
        with maps.normal_scope(self._normal) if maps is not None else nullcontext():
            if color_b is not None:
                mask_b = active & select_b
                region[mask_b] = color_b
                if maps is not None:
                    maps.write_region_mask(
                        x0, y0, x1, y1, mask_b, erase=(color_b == TRANSPARENT_INDEX)
                    )
            if color_a is not None:
                mask_a = active & ~select_b
                region[mask_a] = color_a
                if maps is not None:
                    maps.write_region_mask(
                        x0, y0, x1, y1, mask_a, erase=(color_a == TRANSPARENT_INDEX)
                    )

    def anchor(
        self,
        name: str,
        u: float,
        v: float,
        *,
        kind: str | None = None,
        dir: tuple[int, int] | None = None,
    ) -> AnchorPoint:
        """Register an `AnchorPoint` projected from normalized `(u, v)` coordinates."""
        px, py = self.project(u, v)
        return self._emit_anchor(name, px, py, kind=kind, dir=dir)

    def locations(self, *pts: tuple[float, float]) -> tuple[tuple[float, float], ...]:
        """Return deterministic normalized `(u, v)` coordinates from explicit points."""
        return tuple((float(pt[0]), float(pt[1])) for pt in pts)

    def grid_locations(
        self,
        u: float,
        v: float,
        w: float,
        h: float,
        *,
        cols: int,
        rows: int,
        center: bool = True,
    ) -> tuple[tuple[float, float], ...]:
        """Return deterministic `(u, v)` grid sample points inside `(u, v, w, h)`."""
        if cols <= 0 or rows <= 0:
            return ()
        pts: list[tuple[float, float]] = []
        for r in range(rows):
            rv = v + ((r + 0.5) if center else float(r)) * h / rows
            for c in range(cols):
                cu = u + ((c + 0.5) if center else float(c)) * w / cols
                pts.append((cu, rv))
        return tuple(pts)

    def polar_locations(
        self,
        cu: float,
        cv: float,
        radius: float,
        count: int,
        *,
        start_deg: float = 0.0,
        end_deg: float = 360.0,
        ry: float | None = None,
        endpoint: bool = False,
    ) -> tuple[tuple[float, float], ...]:
        """Return deterministic `(u, v)` points along a circle or ellipse in plane space."""
        if count <= 0:
            return ()
        rx_val = float(radius)
        ry_val = float(ry) if ry is not None else rx_val
        denom = max(1, count - 1) if endpoint else count
        pts: list[tuple[float, float]] = []
        for i in range(count):
            deg = start_deg + (end_deg - start_deg) * (i / denom)
            rad = math.radians(deg)
            pts.append((cu + rx_val * math.cos(rad), cv + ry_val * math.sin(rad)))
        return tuple(pts)
