"""Thin CLI entrypoint for pixelforge commands."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pixelforge import __version__
from pixelforge.cli.candidate_cmd import (
    emit_candidate_new_result,
    list_candidates_workflow,
    promote_candidates_workflow,
    render_candidate_sheet_workflow,
    scaffold_candidate_group,
)
from pixelforge.cli.compose_cmd import (
    compose_hud_workflow,
    compose_scene_workflow,
    parse_mount_arg,
    parse_viewport_size,
)
from pixelforge.cli.critic_cmd import critic_workflow
from pixelforge.cli.diff_cmd import diff_asset
from pixelforge.cli.doctor_cmd import doctor_workflow
from pixelforge.cli.inspect_cmd import (
    inspect_api_workflow,
    inspect_assets_workflow,
    inspect_prefabs_workflow,
    inspect_presets_workflow,
    inspect_scenes_workflow,
    inspect_style_workflow,
)
from pixelforge.cli.mcp_cmd import run_mcp_stdio
from pixelforge.cli.new_cmd import (
    ASSET_KINDS,
    emit_new_result,
    scaffold_new_asset,
    scaffold_new_scene,
    scaffold_new_style,
)
from pixelforge.cli.output import (
    OutputFormat,
    add_format_arguments,
    emit_check_report,
    emit_reference_analysis,
    resolve_output_format,
)
from pixelforge.cli.probe_cmd import probe_asset_workflow
from pixelforge.cli.render_cmd import render_once
from pixelforge.cli.scaffold import scaffold_project
from pixelforge.cli.settings import (
    PixelforgeSettings,
    load_hydra_settings,
    load_pixelforge_settings,
    resolve_build_profile,
    resolve_project_style_id,
)
from pixelforge.cli.ui_kit_cmd import emit_ui_kit_result, scaffold_new_ui_kit
from pixelforge.cli.watch_cmd import watch_loop
from pixelforge.core.prefabs.ui import UI_THEME_NAMES
from pixelforge.core.types import AssetKind
from pixelforge.export.analyze_ref import (
    DitherMode,
    ResampleMode,
    analyze_reference_image,
    emit_spr_snippet,
    parse_sketch_size,
    sanitize_asset_id,
    scaffold_asset_from_analysis,
)
from pixelforge.guard.runner import load_all_styles, run_checks, sync_palette_stubs
from pixelforge.presets import DEFAULT_INIT_PRESET


def _out(line: str) -> None:
    sys.stdout.write(f"{line}\n")


def _err(line: str) -> None:
    sys.stderr.write(f"{line}\n")


def _resolve_root(root_arg: str | None) -> Path:
    return Path(root_arg).resolve() if root_arg else Path.cwd()


def _resolve_dir(root: Path, configured: Path, override: str | None = None) -> Path:
    target = Path(override) if override else configured
    return target if target.is_absolute() else root / target


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _resolve_format_or_err(args: argparse.Namespace) -> OutputFormat | None:
    try:
        return resolve_output_format(args)
    except ValueError as exc:
        _err(str(exc))
        return None


def _cmd_init(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    root = _resolve_root(args.root)
    style_id: str = str(args.style or settings.default_style or DEFAULT_INIT_PRESET)
    created = scaffold_project(root, style_id=style_id, force=bool(args.force))
    for path in created:
        _out(f"created {path}")
    if not created:
        _out("nothing created (use --force to overwrite existing files)")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    try:
        resolve_build_profile(root, args.profile)
    except ValueError as exc:
        _err(str(exc))
        return 1
    if getattr(args, "sync_stubs", False):
        sync_palette_stubs(root)
    report = run_checks(
        root,
        asset_id=args.asset_id,
        strict_orphans=bool(args.strict_orphans),
        strict_craft=bool(args.strict_craft),
    )
    emit_check_report(report, output_format=output_format, out=_out, err=_err)
    return 0 if report.passed else 1


def _cmd_render(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    try:
        profile = resolve_build_profile(root, args.profile)
    except ValueError as exc:
        _err(str(exc))
        return 1

    configured_out = Path(profile.out) if profile.out is not None else settings.out_dir
    indexed_ts_lazy = (
        profile.indexed_ts_lazy if args.indexed_ts_lazy is None else bool(args.indexed_ts_lazy)
    )
    indexed_ts = (
        (profile.indexed_ts or indexed_ts_lazy)
        if args.indexed_ts is None
        else bool(args.indexed_ts)
    ) or indexed_ts_lazy
    ui_css = profile.ui_css if args.ui_css is None else bool(args.ui_css)
    ui_svelte = profile.ui_svelte if args.ui_svelte is None else bool(args.ui_svelte)
    preview_scale = int(args.preview_scale) if args.preview_scale is not None else None
    if preview_scale is not None and preview_scale < 1:
        _err(f"Invalid --preview-scale {preview_scale}: must be >= 1")
        return 2
    return render_once(
        root,
        asset_id=args.asset_id,
        out_dir=_resolve_dir(root, configured_out, args.out),
        sheets_dir=_resolve_dir(root, settings.sheets_dir),
        previews_dir=_resolve_dir(root, settings.previews_dir),
        sheet=profile.sheet if args.sheet is None else bool(args.sheet),
        layers=bool(args.layers),
        animate=profile.animate if args.animate is None else bool(args.animate),
        animate_format=args.animate_format,
        emissive=args.emissive if args.emissive is not None else profile.emissive,
        lut=profile.lut if args.lut is None else bool(args.lut),
        normals=profile.normals if args.normals is None else bool(args.normals),
        height=profile.height if args.height is None else bool(args.height),
        indexed_ts=indexed_ts,
        indexed_ts_lazy=indexed_ts_lazy,
        ui_css=ui_css,
        ui_svelte=ui_svelte,
        atlas=args.atlas if args.atlas is not None else profile.atlas,
        scale=int(args.scale if args.scale is not None else profile.scale),
        preview_scale=preview_scale,
        variant=args.variant if args.variant is not None else profile.variant,
        pack_sheet=bool(args.pack_sheet),
        dir_filter=args.dir,
        pack_filter=args.pack if args.pack is not None else profile.style,
        ids_filter=args.ids,
        output_format=output_format,
        out=_out,
        err=_err,
    )


def _cmd_diff(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    summary_md = _resolve_dir(root, Path(args.summary_md)) if args.summary_md else None
    return diff_asset(
        root,
        asset_id=str(args.asset_id),
        base_ref=str(args.base),
        out_dir=_resolve_dir(root, settings.diffs_dir, args.out),
        scale=int(args.scale),
        variant=args.variant,
        summary_md=summary_md,
        output_format=output_format,
        out=_out,
        err=_err,
    )


def _cmd_watch(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    try:
        profile = resolve_build_profile(root, args.profile)
    except ValueError as exc:
        _err(str(exc))
        return 1

    configured_out = Path(profile.out) if profile.out is not None else settings.out_dir
    indexed_ts_lazy = (
        profile.indexed_ts_lazy if args.indexed_ts_lazy is None else bool(args.indexed_ts_lazy)
    )
    indexed_ts = (
        (profile.indexed_ts or indexed_ts_lazy)
        if args.indexed_ts is None
        else bool(args.indexed_ts)
    ) or indexed_ts_lazy
    ui_css = profile.ui_css if args.ui_css is None else bool(args.ui_css)
    ui_svelte = profile.ui_svelte if args.ui_svelte is None else bool(args.ui_svelte)
    return watch_loop(
        root,
        asset_id=args.asset_id,
        out_dir=_resolve_dir(root, configured_out, args.out),
        sheets_dir=_resolve_dir(root, settings.sheets_dir),
        previews_dir=_resolve_dir(root, settings.previews_dir),
        sheet=profile.sheet if args.sheet is None else bool(args.sheet),
        emissive=args.emissive if args.emissive is not None else profile.emissive,
        lut=profile.lut if args.lut is None else bool(args.lut),
        normals=profile.normals if args.normals is None else bool(args.normals),
        height=profile.height if args.height is None else bool(args.height),
        indexed_ts=indexed_ts,
        indexed_ts_lazy=indexed_ts_lazy,
        ui_css=ui_css,
        ui_svelte=ui_svelte,
        atlas=args.atlas if args.atlas is not None else profile.atlas,
        scale=int(args.scale if args.scale is not None else profile.scale),
        variant=args.variant if args.variant is not None else profile.variant,
        output_format=output_format,
        out=_out,
        err=_err,
        interval=float(args.interval),
        max_cycles=args.max_cycles,
        serve=bool(args.serve),
        serve_host=str(args.host),
        serve_port=int(args.port),
    )


def _cmd_analyze_ref(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    image_path = Path(args.image_path).resolve()

    if not image_path.is_file():
        _err(f"reference image not found: {image_path}")
        return 1

    # INVARIANT: Reference rasters must remain strictly ephemeral and must never live
    # inside `assets/` or `styles/`.
    for forbidden_dir in (root / "assets", root / "styles"):
        if _is_within(image_path, forbidden_dir):
            _err(
                f"refusing reference image inside {forbidden_dir.name}/: "
                "external rasters must not be placed in assets/ or styles/"
            )
            return 1

    try:
        size = parse_sketch_size(str(args.size))
    except ValueError as exc:
        _err(str(exc))
        return 1

    styles = load_all_styles(root / "styles")
    try:
        style_id = resolve_project_style_id(
            explicit_style=args.style,
            default_style=settings.default_style,
            styles=styles,
            styles_dir=root / "styles",
        )
    except ValueError as exc:
        _err(str(exc))
        return 1

    try:
        analysis = analyze_reference_image(
            image_path,
            styles[style_id],
            size=size,
            trim=bool(args.trim),
            include_emissive=bool(args.include_emissive),
            resample=cast(ResampleMode, str(args.resample)),
            dither=cast(DitherMode, str(args.dither)),
            dither_strength=args.dither_strength,
            smooth=bool(args.smooth),
        )
    except (OSError, ValueError) as exc:
        _err(f"failed to analyze reference image {image_path}: {exc}")
        return 1

    spr_snippet = emit_spr_snippet(analysis) if bool(args.emit_spr) else None
    scaffold_source: str | None = None
    scaffold_path: Path | None = None
    if bool(args.scaffold):
        asset_id = (
            sanitize_asset_id(str(args.id)) if args.id else sanitize_asset_id(image_path.stem)
        )
        scaffold_source = scaffold_asset_from_analysis(
            analysis,
            styles[style_id],
            asset_id=asset_id,
            emit_spr=bool(args.emit_spr),
            kind=cast(AssetKind, str(args.kind)),
        )
        if args.out is not None:
            raw_out = Path(str(args.out))
            target_path = (
                raw_out / f"{asset_id}.asset.py"
                if raw_out.is_dir() or raw_out.suffix != ".py"
                else raw_out
            )
            if target_path.exists() and not bool(args.force):
                _err(f"refusing to overwrite existing {target_path} (pass --force to overwrite)")
                return 1
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(scaffold_source, encoding="utf-8")
            scaffold_path = target_path

    emit_reference_analysis(
        analysis,
        output_format=output_format,
        out=_out,
        scaffold_source=scaffold_source,
        scaffold_path=scaffold_path,
        spr_snippet=spr_snippet,
    )
    return 0


def _cmd_compose(args: argparse.Namespace, settings: PixelforgeSettings) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    if bool(args.hud):
        viewport_override: tuple[int, int] | None = None
        if args.viewport is not None:
            try:
                viewport_override = parse_viewport_size(str(args.viewport))
            except ValueError as exc:
                _err(str(exc))
                return 1
        return compose_hud_workflow(
            root,
            ui_target=str(args.parent_id),
            viewport_override=viewport_override,
            backdrop_override=args.backdrop,
            variant=args.variant,
            strict_bounds=bool(args.strict_bounds),
            scale=int(args.scale),
            out_dir=_resolve_dir(root, settings.previews_dir, args.out),
            sheets_dir=_resolve_dir(root, settings.sheets_dir),
            sheet=bool(args.sheet),
            output_format=output_format,
            out=_out,
            err=_err,
        )

    try:
        mounts = [parse_mount_arg(str(raw)) for raw in (args.mount or ())]
    except ValueError as exc:
        _err(str(exc))
        return 1

    return compose_scene_workflow(
        root,
        parent_id=str(args.parent_id),
        mounts=mounts,
        state=args.state,
        frame=int(args.frame),
        variant=args.variant,
        depth_sort=args.depth_sort,
        strict_bounds=bool(args.strict_bounds),
        strict_perspective=bool(args.strict_perspective),
        animate=bool(args.animate),
        animate_format=args.animate_format,
        scale=int(args.scale),
        out_dir=_resolve_dir(root, settings.previews_dir, args.out),
        sheets_dir=_resolve_dir(root, settings.sheets_dir),
        sheet=bool(args.sheet),
        output_format=output_format,
        out=_out,
        err=_err,
    )


def _cmd_critic(args: argparse.Namespace) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    summary_md = _resolve_dir(root, Path(args.summary_md)) if args.summary_md else None
    hydra = load_hydra_settings(root)
    if args.model:
        model = str(args.model)
        allow_dev_model = True
    elif args.tier == "dev":
        model = hydra.model_dev or hydra.model_deep
        allow_dev_model = True
    else:
        model = hydra.model_fast
        allow_dev_model = False

    return critic_workflow(
        root,
        asset_id=args.asset_id,
        base_ref=args.base,
        variant=args.variant,
        category=args.category,
        base_url=hydra.base_url,
        api_key=hydra.api_key,
        model=model,
        allow_dev_model=allow_dev_model,
        timeout_seconds=hydra.timeout_seconds,
        threshold=int(args.threshold),
        summary_md=summary_md,
        output_format=output_format,
        out=_out,
        err=_err,
    )


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = getattr(args, "inspect_target", None)
    if target is None:
        inspect_parser = getattr(args, "_inspect_parser", None)
        if isinstance(inspect_parser, argparse.ArgumentParser):
            inspect_parser.print_help()
        return 0
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    if target == "prefabs":
        return inspect_prefabs_workflow(
            target=args.target,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if target == "api":
        return inspect_api_workflow(
            target=args.target,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if target == "presets":
        return inspect_presets_workflow(
            preset_id=args.preset_id,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    root = _resolve_root(args.root)
    if target == "style":
        return inspect_style_workflow(
            root,
            style_id=args.style_id,
            presets=bool(getattr(args, "presets", False)),
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if target == "assets":
        return inspect_assets_workflow(
            root,
            asset_id=args.asset_id,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if target == "scenes":
        return inspect_scenes_workflow(
            root,
            scene_id=args.scene_id,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    return 2


def _cmd_probe(args: argparse.Namespace) -> int:
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    return probe_asset_workflow(
        root,
        asset_id=str(args.asset_id),
        region=args.region,
        state=args.state,
        frame=int(args.frame),
        show_layers=bool(args.layers),
        output_format=output_format,
        out=_out,
        err=_err,
    )


def _cmd_new(
    args: argparse.Namespace,
    settings: PixelforgeSettings,
    new_parser: argparse.ArgumentParser,
) -> int:
    target: str | None = getattr(args, "new_target", None)
    if target is None:
        new_parser.print_help()
        return 0
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    try:
        if target == "asset":
            result = scaffold_new_asset(
                root,
                name=str(args.name),
                kind=args.kind,
                style=args.style,
                out=args.out,
                force=bool(args.force),
                settings=settings,
            )
        elif target == "scene":
            result = scaffold_new_scene(
                root,
                name=str(args.name),
                parent=args.parent,
                style=args.style,
                out=args.out,
                force=bool(args.force),
                settings=settings,
            )
        elif target == "style":
            result = scaffold_new_style(
                root,
                name=str(args.name),
                from_preset=args.from_preset,
                out=args.out,
                force=bool(args.force),
            )
        elif target == "ui-kit":
            try:
                kit_result = scaffold_new_ui_kit(
                    root,
                    name=str(args.name),
                    theme=str(args.theme),
                    style=args.style,
                    out=args.out,
                    sheet=not bool(args.no_sheet),
                    force=bool(args.force),
                    settings=settings,
                )
            except (ValueError, FileExistsError, FileNotFoundError) as exc:
                _err(f"Error: {exc}")
                return 2
            emit_ui_kit_result(kit_result, output_format=output_format, out=_out)
            return 0
        else:
            new_parser.print_help()
            return 2
    except (ValueError, FileExistsError) as exc:
        _err(f"Error: {exc}")
        return 2
    emit_new_result(result, output_format=output_format, out=_out)
    return 0


def _cmd_candidate(
    args: argparse.Namespace,
    settings: PixelforgeSettings,
    cand_parser: argparse.ArgumentParser,
) -> int:
    action: str | None = getattr(args, "candidate_action", None)
    if action is None:
        cand_parser.print_help()
        return 0
    output_format = _resolve_format_or_err(args)
    if output_format is None:
        return 2
    root = _resolve_root(args.root)
    if action == "new":
        try:
            result = scaffold_candidate_group(
                root,
                group=str(args.group),
                count=int(args.count),
                kind=args.kind,
                style=args.style,
                out=args.out,
                force=bool(args.force),
                settings=settings,
            )
        except (ValueError, FileExistsError) as exc:
            _err(f"Error: {exc}")
            return 2
        emit_candidate_new_result(result, output_format=output_format, out=_out)
        return 0
    if action == "list":
        return list_candidates_workflow(
            root,
            group=args.group,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if action == "sheet":
        return render_candidate_sheet_workflow(
            root,
            group=str(args.group),
            sheets_dir=_resolve_dir(root, settings.sheets_dir),
            previews_dir=_resolve_dir(root, settings.previews_dir),
            animate=bool(args.animate),
            strict_craft=bool(args.strict_craft),
            scale=args.scale,
            variant=args.variant,
            columns=args.columns,
            output_format=output_format,
            out=_out,
            err=_err,
        )
    if action == "promote":
        return promote_candidates_workflow(
            root,
            group=str(args.group),
            selections=list(args.selection),
            dest=args.dest,
            as_id=args.as_id,
            keep=bool(args.keep),
            force=bool(args.force),
            output_format=output_format,
            out=_out,
            err=_err,
        )
    cand_parser.print_help()
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level pixelforge CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pixelforge",
        description="Deterministic compositional indexed pixel art compiler.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    init_p = sub.add_parser("init", help="Scaffold starter style, asset, and .env.example")
    init_p.add_argument(
        "--style",
        default=None,
        help=f"Starter StylePack preset or custom ID (default: {DEFAULT_INIT_PRESET})",
    )
    init_p.add_argument("--force", action="store_true", help="Overwrite existing starter files")
    init_p.add_argument("--root", default=None, help="Project root directory")

    render_p = sub.add_parser("render", help="Compile .asset.py modules into PNGs and manifests")
    render_p.add_argument("asset_id", nargs="?", default=None, help="Optional asset ID filter")
    render_p.add_argument(
        "--profile",
        default=None,
        help="Build profile name from pixelforge.toml or [tool.pixelforge]",
    )
    render_p.add_argument("--out", default=None, help="Output directory")
    render_p.add_argument(
        "--sheet",
        action="store_true",
        default=None,
        help="Generate diagnostic .contact.png",
    )
    render_p.add_argument(
        "--layers",
        action="store_true",
        help="Include isolated per-layer explode view in .contact.png when --sheet is set",
    )
    render_p.add_argument(
        "--animate",
        action="store_true",
        default=None,
        help="Generate animated GIF/APNG previews",
    )
    render_p.add_argument(
        "--animate-format",
        choices=("gif", "apng"),
        default="gif",
        help="Animated preview format when --animate is set (default: gif)",
    )
    render_p.add_argument(
        "--emissive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable emissive mask emission",
    )
    render_p.add_argument(
        "--lut",
        action="store_true",
        default=None,
        help="Emit indexed PNGs + 1D LUT",
    )
    render_p.add_argument(
        "--normals",
        action="store_true",
        default=None,
        help="Emit derived 2D normal map PNGs (_normal.png)",
    )
    render_p.add_argument(
        "--height",
        action="store_true",
        default=None,
        help="Emit derived 2D height map PNGs (_height.png)",
    )
    render_p.add_argument(
        "--indexed-ts",
        action="store_true",
        default=None,
        help="Emit RLE Uint8Array + palette/manifest TypeScript modules",
    )
    render_p.add_argument(
        "--indexed-ts-lazy",
        action="store_true",
        default=None,
        help="Defer RLE decoding in --indexed-ts sprites.generated.ts until frame access",
    )
    render_p.add_argument(
        "--ui-css",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit theme.generated.css (--pf-*, 9-slice, cursor, and bitmap font helpers)",
    )
    render_p.add_argument(
        "--ui-svelte",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit typed Svelte 5 UI primitives kit under ui-svelte/",
    )
    render_p.add_argument(
        "--atlas",
        choices=("aseprite", "texturepacker", "all"),
        default=None,
        help="Emit Aseprite JSON and/or TexturePacker atlas metadata alongside sprites",
    )
    render_p.add_argument("--scale", type=int, default=None, help="Integer nearest-neighbor scale")
    render_p.add_argument(
        "--preview-scale",
        type=int,
        default=None,
        help="Non-destructive integer scale for previews under .pixelforge/previews/",
    )
    render_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    render_p.add_argument(
        "--pack-sheet",
        action="store_true",
        help="Compile a comparative 1x + 2x grid .contact.png across matching assets",
    )
    render_p.add_argument(
        "--dir",
        default=None,
        help="Filter rendered assets by subdirectory under assets/",
    )
    render_p.add_argument(
        "--pack",
        default=None,
        help="Filter rendered assets by StylePack ID",
    )
    render_p.add_argument(
        "--ids",
        default=None,
        help="Filter rendered assets by comma-separated asset IDs",
    )
    add_format_arguments(render_p)
    render_p.add_argument("--root", default=None, help="Project root directory")

    check_p = sub.add_parser("check", help="Run AST static and runtime guard checks")
    check_p.add_argument("asset_id", nargs="?", default=None, help="Optional asset ID filter")
    check_p.add_argument(
        "--profile",
        default=None,
        help="Build profile name from pixelforge.toml or [tool.pixelforge]",
    )
    check_p.add_argument(
        "--strict-orphans",
        action="store_true",
        help="Treat isolated 1x1 orphan pixels as errors",
    )
    check_p.add_argument(
        "--strict-craft",
        action="store_true",
        help="Treat pixel-art craft lint warnings as errors",
    )
    check_p.add_argument(
        "--sync-stubs",
        action="store_true",
        help="Generate or refresh typed *_palette.py stubs before running checks",
    )
    add_format_arguments(check_p)
    check_p.add_argument("--root", default=None, help="Project root directory")

    diff_p = sub.add_parser("diff", help="Generate visual pixel-diff PNG against a git ref")
    diff_p.add_argument("asset_id", help="Asset ID to compare")
    diff_p.add_argument("--base", default="HEAD", help="Git ref baseline (default: HEAD)")
    diff_p.add_argument("--out", default=None, help="Output directory for diff PNGs")
    diff_p.add_argument("--scale", type=int, default=1, help="Integer nearest-neighbor scale")
    diff_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    diff_p.add_argument(
        "--summary-md",
        default=None,
        help="Optional output path for a Markdown PR regression summary",
    )
    add_format_arguments(diff_p)
    diff_p.add_argument("--root", default=None, help="Project root directory")

    watch_p = sub.add_parser("watch", help="Watch .asset.py/.style.py and hot-reload outputs")
    watch_p.add_argument("asset_id", nargs="?", default=None, help="Optional asset ID filter")
    watch_p.add_argument(
        "--profile",
        default=None,
        help="Build profile name from pixelforge.toml or [tool.pixelforge]",
    )
    watch_p.add_argument("--out", default=None, help="Output directory")
    watch_p.add_argument(
        "--sheet",
        action="store_true",
        default=None,
        help="Generate diagnostic .contact.png",
    )
    watch_p.add_argument(
        "--emissive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable emissive mask emission",
    )
    watch_p.add_argument(
        "--lut",
        action="store_true",
        default=None,
        help="Emit indexed PNGs + 1D LUT",
    )
    watch_p.add_argument(
        "--normals",
        action="store_true",
        default=None,
        help="Emit derived 2D normal map PNGs (_normal.png)",
    )
    watch_p.add_argument(
        "--height",
        action="store_true",
        default=None,
        help="Emit derived 2D height map PNGs (_height.png)",
    )
    watch_p.add_argument(
        "--indexed-ts",
        action="store_true",
        default=None,
        help="Emit RLE Uint8Array + palette/manifest TypeScript modules",
    )
    watch_p.add_argument(
        "--indexed-ts-lazy",
        action="store_true",
        default=None,
        help="Defer RLE decoding in --indexed-ts sprites.generated.ts until frame access",
    )
    watch_p.add_argument(
        "--ui-css",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit theme.generated.css (--pf-*, 9-slice, cursor, and bitmap font helpers)",
    )
    watch_p.add_argument(
        "--ui-svelte",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit typed Svelte 5 UI primitives kit under ui-svelte/",
    )
    watch_p.add_argument(
        "--atlas",
        choices=("aseprite", "texturepacker", "all"),
        default=None,
        help="Emit Aseprite JSON and/or TexturePacker atlas metadata alongside sprites",
    )
    watch_p.add_argument("--scale", type=int, default=None, help="Integer nearest-neighbor scale")
    watch_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    watch_p.add_argument("--interval", type=float, default=0.5, help="Poll interval in seconds")
    watch_p.add_argument("--max-cycles", type=int, default=None, help="Stop after N poll cycles")
    watch_p.add_argument(
        "--serve",
        action="store_true",
        help="Start zero-dependency local Preview Studio HTTP server",
    )
    watch_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Preview Studio bind host when --serve is set (default: 127.0.0.1)",
    )
    watch_p.add_argument(
        "--port",
        type=int,
        default=4173,
        help="Preview Studio bind port when --serve is set (default: 4173, 0 for ephemeral)",
    )
    add_format_arguments(watch_p)
    watch_p.add_argument("--root", default=None, help="Project root directory")

    analyze_p = sub.add_parser(
        "analyze-ref",
        help="Extract ephemeral aspect ratio, palette histogram, and ASCII sketch from a reference",
    )
    analyze_p.add_argument(
        "image_path",
        help="Local reference image path (must not be in assets/ or styles/)",
    )
    analyze_p.add_argument("--style", default=None, help="Target StylePack ID")
    analyze_p.add_argument("--size", default="32x32", help="Sketch dimensions WxH (default: 32x32)")
    analyze_p.add_argument(
        "--trim",
        action="store_true",
        help="Auto-crop transparent margins before downscaling and quantization",
    )
    analyze_p.add_argument(
        "--emit-spr",
        action="store_true",
        help="Emit clean ASCII a.spr() grid/color_map scaffolding",
    )
    analyze_p.add_argument(
        "--include-emissive",
        action="store_true",
        help="Allow emissive-flagged palette tokens during quantization (excluded by default)",
    )
    analyze_p.add_argument(
        "--resample",
        choices=("auto", "pixel-snap", "lanczos"),
        default="auto",
        help="Resampling strategy: auto (detect pixel grid), pixel-snap (cell centers), or lanczos",
    )
    analyze_p.add_argument(
        "--dither",
        choices=("none", "bayer4", "floyd-steinberg"),
        default="none",
        help="Optional dithering mode during OKLab quantization (default: none)",
    )
    analyze_p.add_argument(
        "--dither-strength",
        type=float,
        default=None,
        help="Optional dithering strength in [0.0, 1.0] (default: mode-specific)",
    )
    analyze_p.add_argument(
        "--smooth",
        action="store_true",
        help="Apply edge-preserving bilateral smoothing after resampling",
    )
    analyze_p.add_argument(
        "--scaffold",
        action="store_true",
        help="Generate an initial Layer/Plane/StylePack-tokenized .asset.py skeleton",
    )
    analyze_p.add_argument(
        "--kind",
        choices=("sprite", "illustration"),
        default="sprite",
        help="AssetSpec kind when --scaffold is set (default: sprite)",
    )
    analyze_p.add_argument(
        "--id", default=None, help="Asset ID for --scaffold (default: image stem)"
    )
    analyze_p.add_argument(
        "--out",
        default=None,
        help="Optional output .asset.py path or directory when --scaffold is set",
    )
    analyze_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing file when --scaffold --out is set",
    )
    add_format_arguments(analyze_p)
    analyze_p.add_argument("--root", default=None, help="Project root directory")

    compose_p = sub.add_parser(
        "compose",
        help="Mount child prop assets onto parent scenes or compose .ui.py HUD viewports",
    )
    compose_p.add_argument(
        "parent_id",
        help="Parent scene asset ID (e.g. bedroom_desk_iso) or .ui.py ID/path with --hud",
    )
    compose_p.add_argument(
        "--hud",
        action="store_true",
        help="Compose a declarative .ui.py HUD/modal preview onto a target viewport or backdrop",
    )
    compose_p.add_argument(
        "--viewport",
        default=None,
        help="Optional HUD viewport override WxH (e.g. 320x200) when --hud is set",
    )
    compose_p.add_argument(
        "--backdrop",
        default=None,
        help="Optional backdrop scene/asset ID override when --hud is set",
    )
    compose_p.add_argument(
        "--mount",
        action="append",
        default=[],
        help="Mount spec 'prop_id@anchor[:prop_anchor]' (repeatable)",
    )
    compose_p.add_argument("--state", default=None, help="Parent scene state")
    compose_p.add_argument("--frame", type=int, default=0, help="Parent scene frame (default: 0)")
    compose_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    compose_p.add_argument(
        "--depth-sort",
        choices=("z_index", "iso_y"),
        default="z_index",
        help="Mount ordering: explicit z_index (default) or isometric Y + z_index",
    )
    compose_p.add_argument(
        "--animate",
        action="store_true",
        help="Emit synchronized multi-frame animated GIF/APNG preview",
    )
    compose_p.add_argument(
        "--animate-format",
        choices=("gif", "apng"),
        default="gif",
        help="Animated preview format when --animate is set (default: gif)",
    )
    compose_p.add_argument(
        "--strict-bounds",
        action="store_true",
        help="Fail if any mounted prop clips outside the parent canvas",
    )
    compose_p.add_argument(
        "--strict-perspective",
        action="store_true",
        help="Fail if any mounted prop's perspective differs from the parent scene",
    )
    compose_p.add_argument("--scale", type=int, default=1, help="Integer nearest-neighbor scale")
    compose_p.add_argument("--out", default=None, help="Output directory for composed PNG")
    compose_p.add_argument("--sheet", action="store_true", help="Generate composed .contact.png")
    add_format_arguments(compose_p)
    compose_p.add_argument("--root", default=None, help="Project root directory")

    critic_p = sub.add_parser(
        "critic",
        help="Score assets and scenes via internal hydra-llm-router multimodal critic (OpenAI v1)",
    )
    critic_p.add_argument(
        "asset_id",
        nargs="?",
        default=None,
        help="Optional asset or scene ID filter",
    )
    critic_p.add_argument(
        "--base",
        default=None,
        help="Git ref baseline; scores changed assets/styles/scenes with diff context",
    )
    critic_p.add_argument(
        "--threshold",
        type=int,
        default=70,
        help="Minimum passing visual score 0-100 (default: 70)",
    )
    critic_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    critic_p.add_argument(
        "--category",
        choices=("character", "iso_prop", "illustration", "scene", "ui_tilemap", "ui_hud"),
        default=None,
        help="Optional critic rubric category override (default: auto-detect)",
    )
    critic_p.add_argument(
        "--tier",
        choices=("fast", "dev"),
        default="fast",
        help="Review model tier: 'fast' (CI default) or 'dev' (uses LLM_MODEL_DEV/LLM_MODEL_DEEP)",
    )
    critic_p.add_argument(
        "--model",
        default=None,
        help="Optional explicit dev review model override (implies --tier dev)",
    )
    critic_p.add_argument(
        "--summary-md",
        default=None,
        help="Optional output path for a Markdown PR regression summary",
    )
    add_format_arguments(critic_p)
    critic_p.add_argument("--root", default=None, help="Project root directory")

    inspect_p = sub.add_parser(
        "inspect",
        help="Introspect StylePacks, prefabs, core API, assets, and scenes",
    )
    inspect_p.set_defaults(_inspect_parser=inspect_p)
    inspect_sub = inspect_p.add_subparsers(dest="inspect_target")

    inspect_style_p = inspect_sub.add_parser(
        "style",
        help="Inspect StylePack palette tokens grouped by paint/emissive/bright/reflections",
    )
    inspect_style_p.add_argument("style_id", nargs="?", default=None, help="Optional StylePack ID")
    inspect_style_p.add_argument(
        "--presets",
        action="store_true",
        help="List built-in StylePack presets instead of project styles/",
    )
    add_format_arguments(inspect_style_p)
    inspect_style_p.add_argument("--root", default=None, help="Project root directory")

    inspect_presets_p = inspect_sub.add_parser(
        "presets",
        help="Inspect built-in StylePack presets available for `pixelforge init --style`",
    )
    inspect_presets_p.add_argument(
        "preset_id", nargs="?", default=None, help="Optional built-in preset ID"
    )
    add_format_arguments(inspect_presets_p)

    inspect_prefabs_p = inspect_sub.add_parser(
        "prefabs",
        help="Inspect prefab kit signatures and categories",
    )
    inspect_prefabs_p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional category (architecture|furniture|details|atmosphere) or name filter",
    )
    add_format_arguments(inspect_prefabs_p)

    inspect_api_p = inspect_sub.add_parser(
        "api",
        help="Inspect core drawing API methods, signatures, and summaries",
    )
    inspect_api_p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional section (Asset|Layer|Plane|IndexedSurface|tilemap|font) or member name",
    )
    add_format_arguments(inspect_api_p)

    inspect_assets_p = inspect_sub.add_parser(
        "assets",
        help="Inspect asset dimensions, states, anchors, and hitboxes",
    )
    inspect_assets_p.add_argument("asset_id", nargs="?", default=None, help="Optional asset ID")
    add_format_arguments(inspect_assets_p)
    inspect_assets_p.add_argument("--root", default=None, help="Project root directory")

    inspect_scenes_p = inspect_sub.add_parser(
        "scenes",
        help="Inspect declarative .scene.py mounts, states, and strict flags",
    )
    inspect_scenes_p.add_argument("scene_id", nargs="?", default=None, help="Optional scene ID")
    add_format_arguments(inspect_scenes_p)
    inspect_scenes_p.add_argument("--root", default=None, help="Project root directory")

    probe_p = sub.add_parser(
        "probe",
        help="Emit exact pixel ASCII slices, layer bboxes, token histograms, and orphan coords",
    )
    probe_p.add_argument("asset_id", help="Asset ID to probe")
    probe_p.add_argument(
        "--region",
        default=None,
        help="Optional slice region 'x,y,w,h' (defaults to full canvas <=64x64 or opaque bbox)",
    )
    probe_p.add_argument("--state", default=None, help="Asset state (defaults to first state)")
    probe_p.add_argument("--frame", type=int, default=0, help="Frame index (default: 0)")
    probe_p.add_argument(
        "--layers",
        action="store_true",
        help="Include per-layer opaque_bbox and pixel count breakdown",
    )
    add_format_arguments(probe_p)
    probe_p.add_argument("--root", default=None, help="Project root directory")

    new_p = sub.add_parser(
        "new",
        help="Scaffold zero-reference .asset.py, .scene.py, or .style.py modules",
    )
    new_p.set_defaults(_new_parser=new_p)
    new_sub = new_p.add_subparsers(dest="new_target")

    new_asset_p = new_sub.add_parser("asset", help="Scaffold a typed Asset[<Name>Palette] module")
    new_asset_p.add_argument("name", help="Asset ID or filename stem")
    new_asset_p.add_argument(
        "--kind",
        choices=ASSET_KINDS,
        default="iso-prop",
        help="Starter asset kind (default: iso-prop)",
    )
    new_asset_p.add_argument("--style", default=None, help="Target StylePack ID")
    new_asset_p.add_argument("--out", default=None, help="Output file or directory")
    new_asset_p.add_argument("--force", action="store_true", help="Overwrite existing file")
    add_format_arguments(new_asset_p)
    new_asset_p.add_argument("--root", default=None, help="Project root directory")

    new_scene_p = new_sub.add_parser("scene", help="Scaffold a declarative .scene.py module")
    new_scene_p.add_argument("name", help="Scene ID or filename stem")
    new_scene_p.add_argument("--parent", default=None, help="Parent AssetSpec ID")
    new_scene_p.add_argument("--style", default=None, help="Target StylePack ID")
    new_scene_p.add_argument("--out", default=None, help="Output file or directory")
    new_scene_p.add_argument("--force", action="store_true", help="Overwrite existing file")
    add_format_arguments(new_scene_p)
    new_scene_p.add_argument("--root", default=None, help="Project root directory")

    new_style_p = new_sub.add_parser("style", help="Scaffold a StylePack module and sync stub")
    new_style_p.add_argument("name", help="StylePack ID or filename stem")
    new_style_p.add_argument(
        "--from-preset",
        default=None,
        help="Optional built-in preset ID to clone",
    )
    new_style_p.add_argument("--out", default=None, help="Output file or directory")
    new_style_p.add_argument("--force", action="store_true", help="Overwrite existing file")
    add_format_arguments(new_style_p)
    new_style_p.add_argument("--root", default=None, help="Project root directory")

    new_kit_p = new_sub.add_parser(
        "ui-kit",
        help="Scaffold a themed UI component kit and comparative styleguide sheet",
    )
    new_kit_p.add_argument("name", help="Kit ID or directory name")
    new_kit_p.add_argument(
        "--theme",
        choices=UI_THEME_NAMES,
        default="pixel_chamfer",
        help="UI theme preset (default: pixel_chamfer)",
    )
    new_kit_p.add_argument("--style", default=None, help="Target StylePack ID")
    new_kit_p.add_argument("--out", default=None, help="Output directory")
    new_kit_p.add_argument(
        "--no-sheet",
        action="store_true",
        help="Skip generating .pixelforge/sheets/<kit>_styleguide.contact.png",
    )
    new_kit_p.add_argument("--force", action="store_true", help="Overwrite existing files")
    add_format_arguments(new_kit_p)
    new_kit_p.add_argument("--root", default=None, help="Project root directory")

    doctor_p = sub.add_parser(
        "doctor",
        help="Validate toolchain, palette stubs, IDs, git scratch hygiene, and critic config",
    )
    add_format_arguments(doctor_p)
    doctor_p.add_argument("--root", default=None, help="Project root directory")

    mcp_p = sub.add_parser(
        "mcp",
        help="Run the native stdio MCP server for AI editor/agent integration",
    )
    mcp_p.add_argument("--root", default=None, help="Default project root directory")

    cand_p = sub.add_parser(
        "candidate",
        help="Generate, compare, and promote candidate drafts under assets/_candidates/",
    )
    cand_p.set_defaults(_cand_parser=cand_p)
    cand_sub = cand_p.add_subparsers(dest="candidate_action")

    cand_new_p = cand_sub.add_parser(
        "new", help="Scaffold N starter variations inside assets/_candidates/<group>/"
    )
    cand_new_p.add_argument("group", help="Candidate group name")
    cand_new_p.add_argument("--count", type=int, default=3, help="Number of variants (default: 3)")
    cand_new_p.add_argument(
        "--kind",
        choices=ASSET_KINDS,
        default="iso-prop",
        help="Starter asset kind (default: iso-prop)",
    )
    cand_new_p.add_argument("--style", default=None, help="Target StylePack ID")
    cand_new_p.add_argument("--out", default=None, help="Optional output directory under assets/")
    cand_new_p.add_argument("--force", action="store_true", help="Overwrite existing files")
    add_format_arguments(cand_new_p)
    cand_new_p.add_argument("--root", default=None, help="Project root directory")

    cand_list_p = cand_sub.add_parser("list", help="List candidate groups and variants")
    cand_list_p.add_argument("group", nargs="?", default=None, help="Optional candidate group name")
    add_format_arguments(cand_list_p)
    cand_list_p.add_argument("--root", default=None, help="Project root directory")

    cand_sheet_p = cand_sub.add_parser(
        "sheet",
        help="Check, score, and render comparative .candidates.contact.png for a group",
    )
    cand_sheet_p.add_argument("group", help="Candidate group name")
    cand_sheet_p.add_argument(
        "--animate",
        action="store_true",
        help="Emit animated GIF previews under .pixelforge/previews/candidates/<group>/",
    )
    cand_sheet_p.add_argument(
        "--strict-craft",
        action="store_true",
        help="Treat pixel-art craft lint warnings as errors",
    )
    cand_sheet_p.add_argument("--scale", type=int, default=None, help="Zoom factor override")
    cand_sheet_p.add_argument("--variant", default=None, help="Optional StylePack variant name")
    cand_sheet_p.add_argument("--columns", type=int, default=None, help="Grid columns override")
    add_format_arguments(cand_sheet_p)
    cand_sheet_p.add_argument("--root", default=None, help="Project root directory")

    cand_promote_p = cand_sub.add_parser(
        "promote",
        help="Promote one or more candidate winners into production assets/",
    )
    cand_promote_p.add_argument("group", help="Candidate group name")
    cand_promote_p.add_argument(
        "selection",
        nargs="+",
        help="Selected candidate(s): 'v1=final_id' (multiple) or 'v1' (single)",
    )
    cand_promote_p.add_argument(
        "--dest",
        default=None,
        help="Destination subdirectory under assets/ (default: assets/)",
    )
    cand_promote_p.add_argument(
        "--as",
        dest="as_id",
        default=None,
        help="Optional final asset ID override for single-candidate promotion",
    )
    cand_promote_p.add_argument(
        "--keep",
        action="store_true",
        help="Keep candidate drafts in assets/_candidates/<group>/ after promotion",
    )
    cand_promote_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing production target files if present",
    )
    add_format_arguments(cand_promote_p)
    cand_promote_p.add_argument("--root", default=None, help="Project root directory")

    return parser


def _silence_broken_stdout() -> None:
    """Redirect broken stdout fd to devnull so interpreter-exit flush stays silent."""
    try:
        sys.stdout.flush()
        return
    except BrokenPipeError:
        pass
    try:
        fd = sys.stdout.fileno()
    except AttributeError, OSError, ValueError:
        return
    # INVARIANT: Redirect broken stdout fd to devnull so at-exit flush stays silent.
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
    finally:
        os.close(devnull)


def _dispatch(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the matching subcommand handler."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        return 0

    root = _resolve_root(getattr(args, "root", None))
    settings = load_pixelforge_settings(root)
    if args.command == "init":
        return _cmd_init(args, settings)
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "render":
        return _cmd_render(args, settings)
    if args.command == "diff":
        return _cmd_diff(args, settings)
    if args.command == "watch":
        return _cmd_watch(args, settings)
    if args.command == "analyze-ref":
        return _cmd_analyze_ref(args, settings)
    if args.command == "compose":
        return _cmd_compose(args, settings)
    if args.command == "critic":
        return _cmd_critic(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "doctor":
        output_format = _resolve_format_or_err(args)
        if output_format is None:
            return 2
        return doctor_workflow(root, output_format=output_format, out=_out)
    if args.command == "mcp":
        return run_mcp_stdio(root=root)
    if args.command == "new":
        new_parser: argparse.ArgumentParser = getattr(args, "_new_parser", parser)
        return _cmd_new(args, settings, new_parser)
    if args.command == "candidate":
        cand_parser: argparse.ArgumentParser = getattr(args, "_cand_parser", parser)
        return _cmd_candidate(args, settings, cand_parser)

    parser.print_help()
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pixelforge CLI and return a process exit code."""
    try:
        rc = _dispatch(argv)
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
