"""Unit tests for compositional `Asset` and `Layer` context managers."""

from __future__ import annotations

import numpy as np
import pytest

from pixelforge import Asset, AssetSpec, PaletteColor, StylePack
from pixelforge.core.types import TRANSPARENT_INDEX, AnchorPoint, HitboxRect


def _make_test_style() -> StylePack:
    return StylePack(
        id="test-homelab",
        perspective="iso-2:1",
        lighting_angle="top-left",
        outline_index=0,
        palette=(
            PaletteColor(index=0, name="OUTLINE", hex="#0d0e15", flags=("outline",)),
            PaletteColor(index=1, name="SHADOW", hex="#181c28", flags=("shadow",)),
            PaletteColor(index=2, name="SLATE_DARK", hex="#252c3f", flags=("surface",)),
            PaletteColor(index=3, name="SLATE_MID", hex="#3b455e", flags=("surface",)),
            PaletteColor(index=4, name="SLATE_LIGHT", hex="#5e6b8c", flags=("surface",)),
            PaletteColor(index=5, name="METAL_LIGHT", hex="#9aa6bf", flags=("metal",)),
            PaletteColor(index=6, name="FAULT_RED", hex="#f85149", flags=("emissive", "accent")),
            PaletteColor(index=7, name="CYAN_GLOW", hex="#56d4dd", flags=("emissive", "bright")),
            PaletteColor(index=8, name="DUST_LIGHT", hex="#a89984", flags=("surface",)),
            PaletteColor(index=9, name="DUST_DARK", hex="#7c6f64", flags=("surface",)),
            PaletteColor(index=10, name="SHIRT_A", hex="#39669f", flags=("accent",)),
            PaletteColor(index=11, name="SHIRT_B", hex="#3fb950", flags=("accent",)),
            PaletteColor(index=12, name="HAIR_A", hex="#4d3b32", flags=("accent",)),
            PaletteColor(index=13, name="HAIR_B", hex="#e3b341", flags=("accent",)),
        ),
        variants={
            "alt": {"SHIRT_A": "#cc4444"},
        },
    )


def test_compositional_thinkpad_like_asset_and_determinism() -> None:
    """Verify nested layers, planes, bevels, masked scatter, 1px escape hatch, and determinism."""
    style = _make_test_style()
    spec = AssetSpec(
        id="thinkpad_r51_iso",
        style_id="test-homelab",
        width=64,
        height=64,
        perspective="iso-2:1",
        states=("healthy", "dusty"),
        frames=2,
        fps=2,
        seed=510,
    )

    def render_sample(a: Asset) -> None:
        pal = a.pal
        with (
            a.layer("lid", outline=pal.OUTLINE),
            a.plane(p0=(22, 4), p1=(57, 13), p2=(17, 30)) as lid,
        ):
            lid.rect(
                0.0,
                0.0,
                1.0,
                1.0,
                fill=pal.SLATE_DARK,
                bevel=(pal.SLATE_LIGHT, pal.SHADOW),
            )
            lid.rect(0.08, 0.11, 0.84, 0.76, fill=pal.METAL_LIGHT)
            lid.anchor("screen", 0.5, 0.5)

        with (
            a.layer("deck", outline=pal.OUTLINE),
            a.plane(p0=(17, 32), p1=(52, 41), p2=(5, 49)) as deck,
        ):
            deck.rect(0.0, 0.0, 1.0, 1.0, fill=pal.SLATE_MID, extrude_y=3, side=pal.SHADOW)
            deck.grid(0.07, 0.08, 0.83, 0.46, cols=13, rows=4, color=pal.SLATE_DARK)
            deck.dot(0.45, 0.29, pal.FAULT_RED, anchor="trackpoint")

        if a.state == "dusty":
            placed = a.scatter(count=16, colors=(pal.DUST_LIGHT, pal.DUST_DARK), mask="opaque")
            assert placed == 16

        if a.state == "healthy" and a.frame == 0:
            a.put(31, 14, pal.CYAN_GLOW)

        a.hitbox("body", 4, 3, 55, 58)

    a1 = Asset(spec, style, state="dusty", frame=1)
    a2 = Asset(spec, style, state="dusty", frame=1)
    render_sample(a1)
    render_sample(a2)

    assert np.array_equal(a1.root_surface.data, a2.root_surface.data)
    assert a1.anchors == a2.anchors
    assert a1.hitboxes == (HitboxRect(name="body", x=4, y=3, w=55, h=58),)
    assert {pt.name for pt in a1.anchors} == {"screen", "trackpoint"}
    # Dust must only appear on opaque pixels (never on transparent background corner)
    assert a1.get(0, 0) == TRANSPARENT_INDEX

    healthy = Asset(spec, style, state="healthy", frame=0)
    render_sample(healthy)
    assert healthy.get(31, 14) == style.palette[7].index


def test_nested_layers_offset_mirror_sel_out_and_bevel() -> None:
    """Verify nested layer offset stacking, mirror_x, sel_out, bevel, and metadata offsets."""
    style = _make_test_style()
    spec = AssetSpec(
        id="nested_test",
        style_id="test-homelab",
        width=32,
        height=32,
        perspective="front-2.5d",
    )
    a = Asset(spec, style)
    pal = a.pal

    with a.layer("parent", offset=(6, 4)) as parent:
        with a.layer(
            "sym_badge",
            offset=(2, 2),
            size=(8, 6),
            mirror_x="left",
            outline=pal.OUTLINE,
        ) as badge:
            badge.rect(1, 1, 3, 4, pal.METAL_LIGHT)
            badge.anchor("badge_center", 4, 3)
        assert parent.get(3, 3) == pal.METAL_LIGHT
        # Mirrored across x=4 inside 8x6 surface -> x=6 gets METAL_LIGHT, x=7 gets outline
        assert parent.get(8, 3) == pal.METAL_LIGHT
        assert parent.get(9, 3) == pal.OUTLINE

    # Global surface includes parent offset (6, 4) + badge offset (2, 2) = (8, 6)
    assert a.get(9, 7) == pal.METAL_LIGHT
    assert a.anchors == (AnchorPoint(name="badge_center", x=12, y=9),)

    # Sel_out + bevel layer
    with a.layer(
        "chip",
        offset=(16, 16),
        size=(8, 8),
        bevel=(pal.SLATE_LIGHT, pal.SHADOW),
        sel_out=(pal.CYAN_GLOW, pal.OUTLINE, pal.SLATE_DARK),
    ) as chip:
        chip.rect(2, 2, 4, 4, pal.SLATE_MID)
    # Top bevel at (16+2, 16+2) = (18, 18), sel_out top at (18, 17)
    assert a.get(18, 18) == pal.SLATE_LIGHT
    assert a.get(18, 21) == pal.SHADOW
    assert a.get(18, 17) == pal.CYAN_GLOW
    assert a.get(18, 22) == pal.OUTLINE
    assert a.get(17, 19) == pal.SLATE_DARK


def test_avatar_token_overrides_and_atomic_recolor() -> None:
    """Verify palette_override scoping and collision-free recolor for shared-silhouette avatars."""
    style = _make_test_style()
    spec = AssetSpec(
        id="avatar_shared",
        style_id="test-homelab",
        width=16,
        height=16,
        perspective="front-2.5d",
    )

    def draw_avatar(a: Asset) -> None:
        a.rect(4, 2, 8, 4, a.pal.HAIR_A)
        a.rect(4, 6, 8, 6, a.pal.SHIRT_A)

    base = Asset(style=style, spec=spec)
    draw_avatar(base)
    assert base.get(5, 3) == style.palette[12].index  # HAIR_A
    assert base.get(5, 7) == style.palette[10].index  # SHIRT_A

    # Scope-based token override
    swapped = Asset(spec, style)
    with swapped.palette_override({"HAIR_A": "HAIR_B", "SHIRT_A": "SHIRT_B"}):
        draw_avatar(swapped)
    # Outside scope, swapped.pal is restored
    assert swapped.pal["SHIRT_A"] == style.palette[10].index
    assert swapped.get(5, 3) == style.palette[13].index  # HAIR_B
    assert swapped.get(5, 7) == style.palette[11].index  # SHIRT_B

    # Atomic simultaneous swap (A <-> B must not clobber)
    swapped.recolor({"HAIR_B": "HAIR_A", "HAIR_A": "HAIR_B", "SHIRT_B": "SHIRT_A"})
    assert swapped.get(5, 3) == style.palette[12].index  # HAIR_A
    assert swapped.get(5, 7) == style.palette[10].index  # SHIRT_A

    # Keyword override syntax works identically to mapping syntax
    kw_swapped = Asset(spec, style)
    with kw_swapped.palette_override(HAIR_A="HAIR_B", SHIRT_A="SHIRT_B"):
        draw_avatar(kw_swapped)
    assert kw_swapped.get(5, 3) == style.palette[13].index  # HAIR_B
    assert kw_swapped.get(5, 7) == style.palette[11].index  # SHIRT_B


def test_multi_anchor_scene_and_coupled_hitboxes() -> None:
    """Verify scene slot anchors (`hw_slot_*`, `window`, `solar`, `breaker`) and `anchor_hitbox`."""
    style = _make_test_style()
    spec = AssetSpec(
        id="bedroom_desk_iso",
        style_id="test-homelab",
        width=320,
        height=200,
        perspective="iso-2:1",
    )

    with Asset(spec, style) as a:
        pal = a.pal
        a.iso_tile(160, 120, 64, pal.SLATE_DARK)
        a.iso_box(
            220,
            40,
            16,
            12,
            24,
            top=pal.SLATE_LIGHT,
            left=pal.SLATE_MID,
            right=pal.SHADOW,
            outline=pal.OUTLINE,
        )
        a.anchor_slots("hw_slot_", [(80, 110), (120, 120), (160, 130)])
        a.anchor("window", 50, 30)
        a.anchor("solar", 260, 24)
        a.anchor("breaker", 290, 90)
        pt, hb = a.anchor_hitbox("desk", 100, 100, 40, 20, anchor_at="bottom-center")

    assert pt == AnchorPoint(name="desk", x=120, y=120)
    assert hb == HitboxRect(name="desk", x=100, y=100, w=40, h=20)
    names = [anchor.name for anchor in a.anchors]
    assert names == ["hw_slot_0", "hw_slot_1", "hw_slot_2", "window", "solar", "breaker", "desk"]


def test_anchor_and_hitbox_metadata_kind_and_dir() -> None:
    """Verify `kind` and `dir` propagate through Asset, Layer, anchor_slots, and anchor_hitbox."""
    style = _make_test_style()
    spec = AssetSpec(
        id="switch_meta",
        style_id="test-homelab",
        width=32,
        height=32,
        perspective="iso-2:1",
    )

    with Asset(spec, style) as a:
        a.anchor("uplink", 4, 8, kind="sfp", dir=(1, -1))
        a.anchor_slots("port_", [(6, 10), (10, 12)], kind="rj45", dir=(-1, 1))
        a.hitbox("chassis", 2, 2, 20, 12, kind="solid")
        pt, hb = a.anchor_hitbox(
            "psu",
            20,
            4,
            6,
            8,
            anchor_at="center",
            kind="power",
            dir=(0, 1),
        )
        with a.layer("daughter", offset=(2, 3)) as layer:
            layer.anchor("aux", 1, 1, kind="gpio", dir=(0, -1))
            layer.hitbox("aux_box", 0, 0, 4, 4, kind="pin")

    assert pt == AnchorPoint(name="psu", x=23, y=8, kind="power", dir=(0, 1))
    assert hb == HitboxRect(name="psu", x=20, y=4, w=6, h=8, kind="power")
    assert a.anchors == (
        AnchorPoint(name="uplink", x=4, y=8, kind="sfp", dir=(1, -1)),
        AnchorPoint(name="port_0", x=6, y=10, kind="rj45", dir=(-1, 1)),
        AnchorPoint(name="port_1", x=10, y=12, kind="rj45", dir=(-1, 1)),
        AnchorPoint(name="psu", x=23, y=8, kind="power", dir=(0, 1)),
        AnchorPoint(name="aux", x=3, y=4, kind="gpio", dir=(0, -1)),
    )
    assert a.hitboxes == (
        HitboxRect(name="chassis", x=2, y=2, w=20, h=12, kind="solid"),
        HitboxRect(name="psu", x=20, y=4, w=6, h=8, kind="power"),
        HitboxRect(name="aux_box", x=2, y=3, w=4, h=4, kind="pin"),
    )


def test_builder_validation_errors() -> None:
    """Verify fail-loud errors on invalid states, frames, variants, and layer names."""
    style = _make_test_style()
    spec = AssetSpec(
        id="err_test",
        style_id="test-homelab",
        width=8,
        height=8,
        perspective="side",
        states=("idle",),
        frames=2,
    )

    with pytest.raises(ValueError, match="Invalid state"):
        Asset(spec, style, state="missing")
    with pytest.raises(ValueError, match="out of range"):
        Asset(spec, style, frame=2)
    with pytest.raises(ValueError, match="Unknown variant"):
        Asset(spec, style, variant="nope")

    a = Asset(spec, style)
    with pytest.raises(ValueError, match="non-empty"):
        a.layer("")
    # Unentered layer must not corrupt _layer_stack or active surface
    _unused = a.layer("unused")
    assert a.surface is a.root_surface
    a.put(1, 1, 1)
    assert a.root_surface.get(1, 1) == 1

    with pytest.raises(RuntimeError, match="Out-of-order"):
        outer = a.layer("outer")
        with outer:
            inner = a.layer("inner")
            inner.__enter__()
            outer.__exit__(None, None, None)


def test_layer_clip_opaque_prevents_bleed() -> None:
    """Verify `clip='opaque'` alpha-locks child layers to the parent silhouette."""
    style = _make_test_style()
    spec = AssetSpec(
        id="clip_test",
        style_id="test-homelab",
        width=16,
        height=16,
        perspective="side",
        states=("idle",),
    )
    a = Asset(spec, style, track_maps=True, track_layers=True, capture_layers=True)
    with pytest.raises(ValueError, match="Unsupported layer clip"):
        a.layer("bad", clip="invalid")  # type: ignore[arg-type]

    # Parent silhouette: 6x6 square at (4, 4)
    a.rect(4, 4, 6, 6, 1)

    # Child draws across entire 16x16 canvas, but clip="opaque" locks it to (4..9, 4..9).
    with a.layer("shade", clip="opaque") as shade:
        shade.rect(0, 0, 16, 16, 2)

    assert a.get(0, 0) == TRANSPARENT_INDEX
    assert a.get(3, 4) == TRANSPARENT_INDEX
    assert a.get(10, 9) == TRANSPARENT_INDEX
    assert a.get(4, 4) == 2
    assert a.get(9, 9) == 2

    # Offset + sized child layer also clips accurately to parent's opaque region.
    with a.layer("highlight", offset=(2, 2), size=(6, 6), clip="opaque") as hl:
        hl.rect(0, 0, 6, 6, 3)

    assert a.get(2, 2) == TRANSPARENT_INDEX
    assert a.get(4, 4) == 3
    assert a.get(7, 7) == 3
    assert a.get(8, 8) == 2

    assert a.layer_diagnostics[0].pixel_count == 36
    assert a.layer_diagnostics[0].opaque_bbox == (4, 4, 6, 6)
    assert a.captured_layers[1].pixel_count == 16
    assert a.captured_layers[1].opaque_bbox == (4, 4, 4, 4)


def test_layer_modes_and_mirror_y() -> None:
    """Verify `LayerMode` (`add`, `subtract`, `intersect`, `under`, `private`) and `mirror_y`."""
    style = _make_test_style()
    spec = AssetSpec(
        id="layer_modes",
        style_id="test-homelab",
        width=16,
        height=16,
        perspective="side",
        states=("idle",),
    )
    a = Asset(spec, style, track_maps=True)

    with pytest.raises(ValueError, match="Unsupported layer mode"):
        a.layer("bad", mode="nope")  # type: ignore[arg-type]

    a.rect(4, 4, 8, 8, 1)

    # mode="under" paints behind existing pixels
    with a.layer("bg", mode="under") as bg:
        bg.rect(2, 2, 12, 12, 2)
    assert a.get(2, 2) == 2
    assert a.get(4, 4) == 1

    # mode="intersect" alpha-locks to parent's opaque region
    with a.layer("hl", mode="intersect") as hl:
        hl.rect(0, 0, 6, 6, 3)
    assert a.get(0, 0) == TRANSPARENT_INDEX
    assert a.get(2, 2) == 3

    # mode="subtract" carves out parent pixels
    with a.layer("cut", offset=(4, 4), size=(4, 4), mode="subtract") as cut:
        cut.rect(0, 0, 4, 4, 1)
    assert a.get(4, 4) == TRANSPARENT_INDEX
    assert a.get(7, 7) == TRANSPARENT_INDEX
    assert a.get(8, 8) == 1

    # mode="private" executes isolated without compositing onto parent
    with a.layer("scratch", mode="private") as scratch:
        scratch.rect(0, 0, 16, 16, 4)
        assert scratch.get(0, 0) == 4
    assert a.get(0, 0) == TRANSPARENT_INDEX

    # mirror_y on layer and via DrawingMixin
    with a.layer("sym", offset=(0, 0), size=(4, 6), mirror_y=True) as sym:
        sym.put(1, 0, 5)
    assert a.get(1, 5) == 5

    a.put(15, 0, 6)
    a.mirror_y("top")
    assert a.get(15, 15) == 6


def test_declarative_align_and_spatial_distributors() -> None:
    """Verify `align` on primitives and `locations`, `grid_locations`, `polar_locations`."""
    style = _make_test_style()
    spec = AssetSpec(
        id="align_dist_test",
        style_id="test-homelab",
        width=32,
        height=32,
        perspective="iso-2:1",
        states=("idle",),
    )
    a = Asset(spec, style)

    # align="center" and ("max", "min") on rect, rounded_rect, bevel_rect, spr, text
    a.rect(16, 16, 4, 4, 1, align="center")
    assert a.get(14, 14) == 1
    assert a.get(17, 17) == 1
    assert a.get(13, 14) == TRANSPARENT_INDEX

    a.rounded_rect(10, 10, 4, 4, 1, 2, align="max")
    assert a.get(6, 7) == 2
    assert a.get(10, 10) == TRANSPARENT_INDEX

    a.bevel_rect(20, 4, 4, 4, (1, 2, 3), align=("center", "min"))
    assert a.get(18, 4) == 3  # highlight at top-left of (18, 4)

    a.spr(["##", "##"], 28, 28, {"#": 4}, align="max")
    assert a.get(26, 26) == 4
    assert a.get(28, 28) == TRANSPARENT_INDEX

    a.text("A", 16, 28, 5, align=("center", "max"))
    assert np.count_nonzero(a.root_surface.data == 5) > 0

    with pytest.raises(ValueError, match="Unsupported align mode"):
        a.rect(0, 0, 2, 2, 1, align="middle")  # type: ignore[arg-type]

    # Spatial distributors
    assert a.locations((1.4, 2.6), (5, 6)) == ((1, 3), (5, 6))
    assert a.grid_locations(0, 0, 10, 10, cols=2, rows=2) == (
        (2, 2),
        (8, 2),
        (2, 8),
        (8, 8),
    )
    assert a.grid_locations(0, 0, 10, 10, cols=2, rows=2, center=False) == (
        (0, 0),
        (5, 0),
        (0, 5),
        (5, 5),
    )
    iso_pts = a.polar_locations(16, 16, 8, 4, ry=4)
    assert iso_pts == ((24, 16), (16, 20), (8, 16), (16, 12))


def test_builder_region_last_scatter_and_edge_filter() -> None:
    """Verify `last_bounds`, `last_mask`, `scatter(..., region='last')`, and `rim_light`."""
    from pixelforge.core.surface import Select

    style = _make_test_style()
    spec = AssetSpec(
        id="region_select_test",
        style_id="test-homelab",
        width=16,
        height=16,
        perspective="side",
        states=("idle",),
    )
    a = Asset(spec, style)
    a.rect(1, 1, 4, 4, 1)
    a.rect(8, 8, 5, 5, 2)
    assert a.last_bounds == (8, 8, 5, 5)
    assert a.last_mask is not None
    assert a.last_mask[8, 8]
    assert not a.last_mask[1, 1]

    placed = a.scatter(10, 3, region=Select.LAST)
    assert placed == 10
    assert np.all(a.root_surface.data[1:5, 1:5] == 1)

    lit = a.rim_light(4, direction="top", region="last")
    assert lit == 5
    assert a.get(10, 8) == 4
    assert a.get(2, 1) == 1

    # Asset.dither(..., only_colors=...) preserves other colors and transparent pixels
    a.dither(0, 0, 16, 16, 5, 6, pattern="checker", only_colors=(1,))
    assert {a.get(1, 1), a.get(2, 1)} == {5, 6}
    assert a.get(0, 0) == 255
    assert a.get(10, 8) == 4
