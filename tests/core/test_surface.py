"""Unit tests for IndexedSurface framebuffer and pixel-art primitives."""

from __future__ import annotations

import numpy as np
import pytest

from pixelforge.core.surface import IndexedSurface
from pixelforge.core.types import TRANSPARENT_INDEX


def test_surface_init_bounds_put_get_erase_and_clone() -> None:
    """Verify uint8 initialization, integer truncation, OOB clamping, and cloning."""
    with pytest.raises(ValueError, match="positive"):
        IndexedSurface(0, 8)

    surf = IndexedSurface(8, 6)
    assert surf.data.shape == (6, 8)
    assert surf.data.dtype == np.uint8
    assert np.all(surf.data == TRANSPARENT_INDEX)

    surf.put(2.9, 1.8, 4)
    assert surf.get(2, 1) == 4
    assert surf.in_bounds(7, 5)
    assert not surf.in_bounds(8, 5)

    # Out-of-bounds reads/writes are silent and safe
    surf.put(-1, 0, 3)
    surf.put(99, 99, 3)
    assert surf.get(-1, 0) == TRANSPARENT_INDEX

    with pytest.raises(ValueError, match="out of range"):
        surf.put(0, 0, 256)

    cloned = surf.clone()
    surf.erase(2, 1)
    assert surf.get(2, 1) == TRANSPARENT_INDEX
    assert cloned.get(2, 1) == 4

    cloned.clear(7)
    assert np.all(cloned.data == 7)


def test_rect_and_rounded_rect() -> None:
    """Verify filled/stroked rect and pixel-crisp rounded_rect corners."""
    surf = IndexedSurface(10, 10)
    surf.rect(1, 1, 4, 3, 2, fill=True)
    assert np.count_nonzero(surf.data == 2) == 12

    surf.clear()
    surf.rect(1, 1, 4, 4, 5, fill=False)
    assert np.count_nonzero(surf.data == 5) == 12
    assert surf.get(2, 2) == TRANSPARENT_INDEX

    surf.clear()
    surf.rounded_rect(1, 1, 6, 6, radius=1, color=3, fill=True)
    # 6x6 minus 4 corner pixels = 32 pixels
    assert np.count_nonzero(surf.data == 3) == 32
    assert surf.get(1, 1) == TRANSPARENT_INDEX
    assert surf.get(6, 6) == TRANSPARENT_INDEX
    assert surf.get(2, 1) == 3

    surf.clear()
    surf.rounded_rect(0, 0, 8, 8, radius=2, color=4, fill=False)
    assert surf.get(0, 0) == TRANSPARENT_INDEX
    assert surf.get(2, 0) == 4
    assert surf.get(0, 2) == 4
    assert surf.get(4, 4) == TRANSPARENT_INDEX


def test_line_circle_ellipse_polygon_quad_and_fill() -> None:
    """Verify Bresenham line, midpoint circle/ellipse, polygon/quad, and flood fill."""
    surf = IndexedSurface(16, 16)
    surf.line(1, 1, 5, 5, 1)
    for i in range(1, 6):
        assert surf.get(i, i) == 1

    surf.clear()
    surf.circle(8, 8, 3, 2, fill=False)
    assert surf.get(8, 5) == 2
    assert surf.get(8, 8) == TRANSPARENT_INDEX
    surf.fill(8, 8, 6)
    assert surf.get(8, 8) == 6
    assert surf.get(0, 0) == TRANSPARENT_INDEX

    surf.clear()
    surf.ellipse(8, 8, 5, 3, 4, fill=True)
    assert surf.get(8, 8) == 4
    assert surf.get(3, 8) == 4
    assert surf.get(13, 8) == 4
    assert surf.get(8, 4) == TRANSPARENT_INDEX

    surf.clear()
    surf.quad((2, 2), (10, 2), (12, 8), (4, 8), 9)
    assert surf.get(7, 5) == 9
    assert surf.get(2, 2) == 9
    assert surf.get(12, 8) == 9


def test_dither_patterns_and_masks() -> None:
    """Verify Bayer 2x2, Bayer 4x4, and checker dithering with opaque mask."""
    surf = IndexedSurface(8, 8)
    surf.dither(0, 0, 4, 4, 1, 2, pattern="bayer2", ratio=0.5)
    assert np.count_nonzero(surf.data[0:4, 0:4] == 1) == 8
    assert np.count_nonzero(surf.data[0:4, 0:4] == 2) == 8

    surf.clear()
    surf.dither(0, 0, 4, 4, 1, 2, pattern="bayer4", ratio=0.25)
    assert np.count_nonzero(surf.data[0:4, 0:4] == 2) == 4
    assert np.count_nonzero(surf.data[0:4, 0:4] == 1) == 12

    surf.clear()
    surf.rect(1, 1, 2, 2, 9)
    surf.dither(0, 0, 4, 4, 1, 2, pattern="checker", ratio=0.5, mask="opaque")
    assert surf.get(0, 0) == TRANSPARENT_INDEX
    assert {surf.get(1, 1), surf.get(2, 1)} == {1, 2}

    # only_colors restricts dithering to matching pixel values even with mask="all"
    surf.clear()
    surf.rect(0, 0, 4, 4, 1, fill=True)
    surf.rect(4, 0, 4, 4, 2, fill=True)
    surf.dither(0, 0, 8, 8, 3, 4, pattern="checker", ratio=0.5, only_colors=(1,))
    assert {surf.get(0, 0), surf.get(1, 0)} == {3, 4}
    assert np.all(surf.data[0:4, 4:8] == 2)
    assert np.all(surf.data[4:8, 0:8] == TRANSPARENT_INDEX)

    # Empty only_colors is a clean no-op
    before = surf.data.copy()
    surf.dither(0, 0, 8, 8, 5, 6, only_colors=())
    assert np.array_equal(surf.data, before)


def test_spr_blit_mirror_flip_outline_sel_out_and_edge_mask() -> None:
    """Verify ASCII sprites, layer blits, symmetry transforms, and outline passes."""
    layer = IndexedSurface(4, 4)
    layer.spr(
        [
            ".AA.",
            "ABBA",
            ".AA.",
        ],
        0,
        0,
        {"A": 1, "B": 2},
    )
    assert layer.get(0, 0) == TRANSPARENT_INDEX
    assert layer.get(1, 0) == 1
    assert layer.get(1, 1) == 2

    canvas = IndexedSurface(8, 8)
    canvas.blit_layer(layer, 2, 2)
    assert canvas.get(3, 2) == 1
    assert canvas.get(3, 3) == 2

    # Mirror left half to right half
    sym = IndexedSurface(6, 3)
    sym.put(0, 1, 3)
    sym.put(1, 0, 4)
    sym.mirror_x("left")
    assert sym.get(5, 1) == 3
    assert sym.get(4, 0) == 4

    sym.flip_x()
    assert sym.get(0, 1) == 3
    sym.flip_y()
    assert sym.get(4, 2) == 4

    # Auto outline
    outlined = IndexedSurface(5, 5)
    outlined.put(2, 2, 1)
    outlined.auto_outline(9)
    assert outlined.get(2, 1) == 9
    assert outlined.get(2, 3) == 9
    assert outlined.get(1, 2) == 9
    assert outlined.get(3, 2) == 9
    assert outlined.get(1, 1) == TRANSPARENT_INDEX

    # Selective outline
    sel = IndexedSurface(5, 5)
    sel.put(2, 2, 1)
    sel.sel_out(top_color=7, bottom_color=8, side_color=6)
    assert sel.get(2, 1) == 7
    assert sel.get(2, 3) == 8
    assert sel.get(1, 2) == 6
    assert sel.get(3, 2) == 6

    # Edge mask
    bevel = IndexedSurface(5, 5)
    bevel.rect(1, 1, 3, 3, 2)
    bevel.edge_mask(top_color=10, bottom_color=11)
    assert bevel.get(2, 1) == 10
    assert bevel.get(2, 2) == 2
    assert bevel.get(2, 3) == 11


def test_bevel_rect_directional_angles_recessed_and_outline() -> None:
    """Verify `bevel_rect` respects lighting_angle, recessed mode, thickness, and outline."""
    surf = IndexedSurface(8, 8)
    surf.bevel_rect(0, 0, 8, 8, (1, 2, 3), lighting_angle="top-left", outline=0)
    # 1px outer border
    assert surf.get(0, 0) == 0
    assert surf.get(7, 7) == 0
    # Interior top-left highlight (3) and bottom-right shadow (1) with mid fill (2)
    assert surf.get(1, 1) == 3
    assert surf.get(2, 1) == 3
    assert surf.get(1, 2) == 3
    assert surf.get(6, 6) == 1
    assert surf.get(5, 6) == 1
    assert surf.get(6, 5) == 1
    assert surf.get(3, 3) == 2

    # Top-right angle swaps left/right highlight vs shadow
    surf_tr = IndexedSurface(6, 6)
    surf_tr.bevel_rect(0, 0, 6, 6, (1, 2, 3), lighting_angle="top-right")
    assert surf_tr.get(5, 0) == 3
    assert surf_tr.get(0, 5) == 1

    # Recessed swaps highlight and shadow
    surf_rec = IndexedSurface(6, 6)
    surf_rec.bevel_rect(0, 0, 6, 6, (1, 2, 3), lighting_angle="top-left", recessed=True)
    assert surf_rec.get(0, 0) == 1
    assert surf_rec.get(5, 5) == 3


def test_shade_volume_directional_dither_and_outline_preservation() -> None:
    """Verify `shade_volume` shades opaque pixels dark-to-light and preserves outlines."""
    surf = IndexedSurface(10, 10)
    surf.rect(1, 1, 8, 8, 2)
    surf.rect(1, 1, 8, 8, 0, fill=False)
    shaded = surf.shade_volume((1, 2, 3, 4), lighting_angle="top-left", outline_color=0)
    assert shaded == 36
    # Outline stays untouched
    assert surf.get(1, 1) == 0
    assert surf.get(8, 8) == 0
    # Lit corner (top-left interior) is brightest, shadow corner (bottom-right) is darkest
    assert surf.get(2, 2) == 4
    assert surf.get(7, 7) == 1

    # Top-right lighting moves highlight to top-right
    surf_tr = IndexedSurface(8, 8)
    surf_tr.rect(1, 1, 6, 6, 2)
    surf_tr.shade_volume((1, 2, 3, 4), lighting_angle="top-right", dither=True)
    assert surf_tr.get(6, 1) >= surf_tr.get(1, 6)


def test_asset_and_layer_ramp_primitives() -> None:
    """Verify `Asset` and `Layer` resolve named StylePack ramps in `bevel_rect`/`shade_volume`."""
    from pixelforge.core.builder import Asset
    from pixelforge.core.types import AssetSpec
    from pixelforge.presets import load_preset_style

    style = load_preset_style("sweetie-16")
    spec = AssetSpec(
        id="ramp_probe",
        style_id="sweetie-16",
        perspective="iso-2:1",
        width=16,
        height=16,
    )
    a = Asset(spec, style)
    a.bevel_rect(1, 1, 6, 6, ramp="slate", outline=a.pal.INK)
    slate = a.pal.ramp("slate")
    assert a.get(1, 1) == a.pal.INK
    assert a.get(2, 2) == slate[-1]
    assert a.get(5, 5) == slate[0]

    with a.layer("orb", outline=a.pal.INK) as layer:
        layer.circle(11, 11, 3, a.pal.SLATE_M, fill=True)
        count = layer.shade_volume("slate")
        assert count > 0
        assert slate.index(layer.get(10, 9)) > slate.index(layer.get(12, 13))


def test_organic_primitives_bezier_arc_capsule_and_cleanup_jaggies() -> None:
    """Verify `bezier`, `arc`, `capsule`, and `cleanup_jaggies` on `IndexedSurface`."""
    s = IndexedSurface(32, 32, track_maps=True)

    # Quadratic & cubic bezier
    s.bezier([(2, 2), (10, 0), (14, 12)], 1)
    assert s.get(2, 2) == 1
    assert s.get(14, 12) == 1
    assert np.count_nonzero(s.data == 1) >= 12

    # Circular arc (top half of circle)
    s.clear()
    s.arc(16, 16, 6, 180.0, 360.0, 2)
    assert s.get(10, 16) == 2
    assert s.get(16, 10) == 2
    assert s.get(22, 16) == 2
    assert s.get(16, 22) == TRANSPARENT_INDEX

    # Capsule (filled and stroked)
    s.clear()
    s.capsule(6, 16, 24, 16, 3, 3, fill=True)
    assert s.get(6, 16) == 3
    assert s.get(24, 16) == 3
    assert s.get(15, 13) == 3
    assert s.get(15, 19) == 3
    assert s.get(15, 12) == TRANSPARENT_INDEX

    s_stroke = IndexedSurface(32, 32)
    s_stroke.capsule(6, 16, 24, 16, 3, 4, fill=False)
    assert s_stroke.get(15, 13) == 4
    assert s_stroke.get(15, 16) == TRANSPARENT_INDEX

    # cleanup_jaggies removes 1px L-corner while preserving solid filled shapes
    s_jag = IndexedSurface(16, 16, track_maps=True)
    for pt in ((2, 2), (3, 2), (3, 3), (4, 3), (4, 4)):
        s_jag.put(pt[0], pt[1], 1)
    s_jag.rect(10, 10, 4, 4, 2, fill=True)
    removed = s_jag.cleanup_jaggies(only_colors=(1,))
    assert removed >= 1
    assert s_jag.get(10, 10) == 2
    assert np.count_nonzero(s_jag.data == 2) == 16


def test_selective_outline_outer_and_interior_seams() -> None:
    """Verify `selective_outline` outlines outer silhouettes and optional interior seams."""
    surf = IndexedSurface(10, 10, track_maps=True)
    surf.rect(2, 2, 3, 4, 2, fill=True)
    surf.rect(5, 2, 3, 4, 4, fill=True)
    surf.selective_outline(outer_color=0, inner_color=1)

    # Outer alpha boundary gets dark outline (0)
    assert surf.get(1, 3) == 0
    assert surf.get(8, 3) == 0
    assert surf.get(4, 1) == 0
    assert surf.get(4, 6) == 0
    # Corners remain transparent
    assert surf.get(1, 1) == TRANSPARENT_INDEX

    # Interior seam between material 2 (x=4) and material 4 (x=5) gets 1px mid-tone (1)
    assert surf.get(5, 3) == 1
    assert surf.get(4, 3) == 2
    assert surf.get(6, 3) == 4

    # Bounds and ignore_colors restrict outer/inner outlining
    bounded = IndexedSurface(10, 10)
    bounded.rect(1, 1, 2, 2, 3, fill=True)
    bounded.rect(6, 6, 2, 2, 5, fill=True)
    bounded.selective_outline(outer_color=0, bounds=(0, 0, 5, 5), ignore_colors=(5,))
    assert bounded.get(0, 1) == 0
    assert bounded.get(5, 6) == TRANSPARENT_INDEX

    # DrawingMixin exposes selective_outline on Asset
    from pixelforge.core.builder import Asset
    from pixelforge.core.types import AssetSpec
    from pixelforge.presets import load_preset_style

    style = load_preset_style("cozy-32")
    spec = AssetSpec(
        id="sel_outline_probe",
        style_id="cozy-32",
        perspective="iso-2:1",
        width=12,
        height=12,
    )
    a = Asset(spec, style)
    a.rect(2, 2, 4, 6, a.pal["OAK_M"], fill=True)
    a.rect(6, 2, 4, 6, a.pal["CREAM"], fill=True)
    a.selective_outline(a.pal["COCOA_OUTLINE"], a.pal["ESPRESSO"])
    assert a.get(1, 4) == a.pal["COCOA_OUTLINE"]
    assert a.get(6, 4) == a.pal["ESPRESSO"]


def test_surface_subtract_under_and_mirror_y() -> None:
    """Verify `subtract_layer`, `blit_under`, and `mirror_y` pixel + map semantics."""
    dst = IndexedSurface(8, 8, track_maps=True)
    dst.rect(2, 2, 4, 4, 1, fill=True)

    # blit_under writes only where destination is transparent
    under = IndexedSurface(8, 8, track_maps=True)
    under.rect(1, 1, 6, 6, 2, fill=True)
    dst.blit_under(under, 0, 0)
    assert dst.get(1, 1) == 2
    assert dst.get(2, 2) == 1  # existing pixel preserved

    # subtract_layer clears opaque sub-layer pixels and resets maps
    cut = IndexedSurface(4, 4, track_maps=True)
    cut.rect(0, 0, 2, 2, 5, fill=True)
    dst.subtract_layer(cut, 2, 2)
    assert dst.get(2, 2) == TRANSPARENT_INDEX
    assert dst.get(3, 3) == TRANSPARENT_INDEX
    assert dst.get(4, 4) == 1
    assert dst.maps is not None
    assert float(dst.maps.height_data[2, 2]) == 0.0

    # mirror_y mirrors top onto bottom and bottom onto top
    sym = IndexedSurface(4, 6)
    sym.put(1, 0, 7)
    sym.put(2, 1, 8)
    sym.mirror_y("top")
    assert sym.get(1, 5) == 7
    assert sym.get(2, 4) == 8

    sym_b = IndexedSurface(4, 6)
    sym_b.put(1, 5, 9)
    sym_b.mirror_y("bottom")
    assert sym_b.get(1, 0) == 9


def test_last_region_selectors_and_edge_filter_rim_light() -> None:
    """Verify `last_bounds`, `last_mask`, `region='last'`, `edge_filter`, and `rim_light`."""
    from pixelforge.core.surface import Select

    surf = IndexedSurface(16, 16)
    assert surf.last_bounds is None
    assert surf.last_mask is None

    # Draw first shape (untouched by region="last" after second shape)
    surf.rect(1, 1, 4, 4, 1, fill=True)
    assert surf.last_bounds == (1, 1, 4, 4)

    # Draw second shape (circle) and verify last_mask tracks exact circle pixels
    surf.circle(10, 10, 3, 2, fill=True)
    assert surf.last_bounds == (7, 7, 7, 7)
    mask = surf.last_mask
    assert mask is not None
    assert mask[10, 10]
    assert not mask[7, 7]  # corner outside circle

    # shade_volume with region=Select.LAST only shades the circle, not rect at (1, 1)
    shaded = surf.shade_volume((10, 11, 12), region=Select.LAST)
    assert shaded > 0
    assert surf.get(2, 2) == 1

    # dither with region="last" only dithers the circle
    surf.rect(1, 1, 4, 4, 1, fill=True)
    surf.rect(8, 8, 4, 4, 2, fill=True)
    surf.dither(0, 0, 16, 16, 3, 4, pattern="checker", region="last")
    assert surf.get(2, 2) == 1
    assert surf.get(8, 8) in (3, 4)

    # selective_outline with region="last" only outlines the second rect
    surf2 = IndexedSurface(16, 16)
    surf2.rect(1, 1, 3, 3, 1, fill=True)
    surf2.rect(9, 9, 3, 3, 2, fill=True)
    surf2.selective_outline(0, region="last")
    assert surf2.get(0, 1) == TRANSPARENT_INDEX
    assert surf2.get(8, 10) == 0

    # directional edge_filter & rim_light with only_colors
    surf3 = IndexedSurface(10, 10)
    surf3.rect(2, 2, 4, 4, 1, fill=True)
    surf3.rect(6, 2, 2, 4, 2, fill=True)
    count = surf3.rim_light(9, direction="top_left", only_colors=(1,))
    assert count > 0
    assert surf3.get(2, 2) == 9  # top-left of color 1
    assert surf3.get(6, 2) == 2  # color 2 untouched
    assert surf3.edge_filter("right", 8, only_colors=(2,)) == 4
    assert surf3.get(7, 3) == 8


def test_morphology_dilate_erode_and_sweep() -> None:
    """Verify `dilate`, `erode`, and discrete 2D `sweep` along polylines and Bezier paths."""
    surf = IndexedSurface(16, 16)
    surf.rect(6, 6, 4, 4, 2, fill=True)
    added = surf.dilate(1)
    assert added == 16  # 4 edges * 4px (4-connected disk for r=1)
    assert surf.get(5, 6) == 2
    assert surf.get(5, 5) == TRANSPARENT_INDEX

    # dilate with explicit color
    added2 = surf.dilate(1, color=3)
    assert added2 > 0
    assert surf.get(5, 5) == 3

    # erode shrinks back
    removed = surf.erode(1)
    assert removed > 0
    assert surf.get(5, 5) == TRANSPARENT_INDEX

    # sweep along polyline with shade, highlight, outline
    tube = IndexedSurface(32, 24)
    tube.sweep(((4, 12), (16, 12), (26, 8)), 2, 5, shade=6, highlight=7, outline=0)
    assert tube.get(10, 12) == 5
    assert tube.get(10, 10) == 7  # top highlight
    assert tube.get(10, 14) == 6  # bottom shade
    assert tube.get(10, 9) == 0  # outer outline

    # sweep along Bezier curve
    bz = IndexedSurface(32, 32)
    bz.sweep(((4, 24), (16, 4), (28, 24)), 2, 4, bezier=True, steps=12)
    assert bz.get(4, 24) == 4
    assert bz.get(16, 14) == 4
    assert bz.get(28, 24) == 4
