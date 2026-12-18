# pixelforge

Deterministic Python compositional indexed pixel art compiler (`build123d`-style), CLI/SDK, and multimodal visual critic toolchain producing binary-alpha PNGs, animated spritesheets, emissive/normal/height maps, pixel UI kits, typed Svelte 5 manifests, and indexed `Uint8Array` framebuffer bundles with zero mixels.

**[English](README.md)** | **[Português (Brasil)](README.pt-br.md)**

[![CI](https://github.com/yegear1/pixelforge/actions/workflows/ci.yml/badge.svg)](https://github.com/yegear1/pixelforge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yegear1/pixelforge)](https://github.com/yegear1/pixelforge/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Python >= 3.14](https://img.shields.io/badge/Python-%3E%3D3.14_(uv)-3776AB.svg)](pyproject.toml)

---

## Features

- **Compositional `build123d`-style API & prefab kits:** Context managers (`with a.layer(...)`, `with a.plane(...)`) with automatic and selective outlines (`sel_out`, `selective_outline`), alpha-lock clipping, `2:1` isometric primitives (`iso_box`, `iso_cone`, `iso_arch_extrude`, `iso_room_shell`, `iso_round_room_shell`, `iso_vehicle_shell`), reusable interior/exterior/UI prefabs, and 1px surgical escape hatches (`put`, `erase`, `spr`).
- **Zero-mixel `numpy` `uint8` indexed framebuffer:** Integer-coordinate surfaces map indices `0..254` to semantic `StylePack` tokens while reserving `255` permanently for binary alpha (`0`).
- **Semantic palettes, presets & LUT swaps:** Ships 9 built-in `StylePack` presets (`sweetie-16`, `cozy-32`, `cozy-pastel`, `endesga-32`, `homelab-16bit`, `topdown-rpg`, `scifi-neon`, `retro-pocket-4`, `ink-1bit`) with material flags, color ramps, reflection tables, and lossless state/variant swaps.
- **Headless multi-target exports:** Compiles binary-alpha PNGs, horizontal spritesheets, emissive masks, `--lut` 1D textures, `--normals`/`--height` maps, Aseprite/TexturePacker/BMFont atlases, Svelte 5 `manifest.json` + `manifest.d.ts`, `--indexed-ts` RLE/base64 `Uint8Array` bundles, `--ui-css` (`theme.generated.css`), and `--ui-svelte` primitives.
- **Scenes, tilemaps, UI kits & HUD previews:** Supports declarative multi-prop scenes (`*.scene.py`), 16/47-tile autotilers, themed UI kit scaffolding (`new ui-kit` across 4 themes), proportional Latin-1 bitmap fonts, and full-viewport HUD previews (`*.ui.py` via `compose --hud`).
- **Multimodal visual critic & candidate workflow:** Generates `.contact.png` diagnostic sheets, `.gif`/`.apng` previews, git pixel diffs (`diff`), pixel/layer slices (`probe`), multi-variant candidate sheets (`candidate`), a live Preview Studio (`watch --serve`), an OpenAI v1 multimodal critic (`critic`), and a native stdio MCP server (`mcp`).
- **AST + runtime guard suite (`pixelforge check`):** Blocks non-deterministic randomness, external raster imports, raw `#rrggbb` literals, I/O/`eval`, non-binary alpha, and out-of-palette pixels while enforcing pixel-art craft lints, scene/UI ergonomics, and typed palette stub sync.

## Architecture

```mermaid
flowchart LR
    Style["StylePack (*.style.py)"] --> Author["Asset / Scene / UI Module (*.asset.py, *.scene.py, *.ui.py)"]
    Author --> Guard["AST + Runtime Guards (pixelforge check)"]
    Author --> Core["pixelforge.core (numpy uint8, Layer, Plane, Iso, Prefabs)"]
    Core --> QA["Contact Sheets (.contact.png), GIF/APNG & Studio (watch --serve)"]
    QA --> Critic["Visual Critic (Human, MCP Agent, or pixelforge critic)"]
    Critic -->|"Coordinate Fixes"| Author
    Core --> Export["pixelforge.export (PNG, Emissive, LUT, Normal/Height, Atlas, Indexed-TS, UI CSS/Svelte)"]
    Export --> Consumer["Game Engine / Svelte 5 App (manifest.d.ts / Framebuffer / WebGL2)"]
```

See [`docs/DESIGN_V2.md`](docs/DESIGN_V2.md) for full compiler contracts and [`docs/adr/decisions.md`](docs/adr/decisions.md) for architectural decisions.

## Install

Requires Python `>= 3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install globally as an isolated uv CLI tool
uv tool install git+https://github.com/yegear1/pixelforge.git

# Or run ephemerally without installing globally
uvx --from git+https://github.com/yegear1/pixelforge.git pixelforge --help

# Or add as a dev dependency inside a consumer project
uv add --dev "pixelforge @ git+https://github.com/yegear1/pixelforge.git"
```

Pass `--root <path>` on any command to resolve `styles/`, `assets/`, `pixelforge.toml`, `.env`, `dist/`, and `.pixelforge/` relative to an external consumer repository.

## Usage

### Project Workflow

```bash
# Initialize a project with a built-in StylePack preset (default: sweetie-16)
pixelforge init --style cozy-32 --root /path/to/game-repo

# Scaffold an asset or a themed pixel UI kit, then sync typed palette stubs
pixelforge new asset terminal_desk --kind iso-prop --root /path/to/game-repo
pixelforge new ui-kit hud --theme pixel_chamfer --root /path/to/game-repo
pixelforge check --sync-stubs --root /path/to/game-repo

# Compile sprites, manifests, and diagnostic contact sheets
pixelforge render --emissive --lut --sheet --root /path/to/game-repo

# Hot-reload outputs and launch the local Preview Studio (http://127.0.0.1:4173)
pixelforge watch --out static/sprites --serve --root /path/to/game-repo
```

### Choosing a Creation Workflow

| Use Case | Workflow | Command Pattern |
| :--- | :--- | :--- |
| Props, furniture, items, icons, tiles, animated sprites | **Procedural CAD** (`Layer`/`Plane`/`iso_box`/`spr`) | `pixelforge new asset <id> --kind iso-prop` → edit `.asset.py` → `check --strict-craft` |
| Exploring 2–4 visual concepts before committing | **Multi-Candidate** (`assets/_candidates/`) | `pixelforge candidate new <group> --count 3` → `candidate sheet` → `candidate promote` |
| Multi-prop rooms, dioramas & HUD layouts | **Scene / UI Composition** (`*.scene.py` / `*.ui.py`) | `pixelforge new scene <id>` / `new ui-kit <name>` → `pixelforge compose` |
| Portraits, cutscenes & external pixel-art imports | **Hybrid Pixel-Snap** (`kind="illustration"`) | `pixelforge analyze-ref <img.png> --size 256x192 --resample auto --dither none --emit-spr --scaffold --kind illustration --out assets/` |
| Photo/render retro VGA conversion or proportion guide | **Direct Reference** (`lanczos` + dither) | `pixelforge analyze-ref <photo.png> --size 256x192 --resample lanczos --smooth --dither floyd-steinberg --dither-strength 0.35 --emit-spr --scaffold --kind illustration` |

### Svelte 5 Integration

- **Standard PNG + WebGL2 (`web-ui` profile):** Run `pixelforge render --profile web-ui --emissive --lut --ui-svelte` (or `pixelforge watch --out ../my-svelte-game/static/sprites`) to emit `manifest.json`, `manifest.d.ts`, `theme.generated.css` (`--pf-*` palette tokens, integer-scaled 9-slice border classes, cursor hotspots), and zero-dependency Svelte 5 runes primitives under `ui-svelte/`.
- **CPU Indexed Framebuffer (`framebuffer-ui` profile / `--indexed-ts`):** Run `pixelforge render --profile framebuffer-ui` (or `--indexed-ts-lazy`) to emit `dist/indexed/palette.generated.ts` (`PALETTE_HEX`, `EMISSIVE`, `BRIGHT`, `REFL`), `dist/indexed/sprites.generated.ts` (RLE/base64 `Uint8Array` index buffers with `255 = transparent`), and `dist/indexed/manifest.generated.ts`. Filtered single-asset `--indexed-ts` builds still include sibling assets from the active `StylePack` so partial runs never truncate the bundle.

### CLI Reference

All diagnostic commands default to compact LLM-friendly output (`--format llm|json|human`, aliases `--json` and `--human`).

```bash
# Project & module scaffolding
pixelforge init [--style sweetie-16] [--force] [--root .]
pixelforge new {asset|scene|style|ui-kit} <name> [--kind iso-prop|front-prop|character|tile-blob47|9slice|font] [--parent <asset_id>] [--from-preset <preset_id>] [--theme pixel_chamfer|rpg_wood|flat_crt|minimal_1bit] [--no-sheet] [--style <id>] [--out PATH] [--force] [--format llm|json|human] [--root .]

# Compilation, hot-reload & validation
pixelforge render [asset_id] [--profile <name>] [--out dist] [--sheet] [--layers] [--pack-sheet] [--dir <subdir>] [--pack <style_id>] [--ids <a,b>] [--animate] [--animate-format gif|apng] [--emissive|--no-emissive] [--lut] [--normals] [--height] [--indexed-ts] [--indexed-ts-lazy] [--ui-css|--no-ui-css] [--ui-svelte|--no-ui-svelte] [--atlas aseprite|texturepacker|all] [--scale 1] [--preview-scale N] [--variant <name>] [--format llm|json|human] [--root .]
pixelforge watch [asset_id] [--profile <name>] [--out dist] [--sheet] [--emissive|--no-emissive] [--lut] [--normals] [--height] [--indexed-ts] [--indexed-ts-lazy] [--ui-css|--no-ui-css] [--ui-svelte|--no-ui-svelte] [--atlas aseprite|texturepacker|all] [--scale 1] [--variant <name>] [--interval 0.5] [--max-cycles N] [--serve] [--host 127.0.0.1] [--port 4173] [--format llm|json|human] [--root .]
pixelforge check [asset_id] [--profile <name>] [--strict-orphans] [--strict-craft] [--sync-stubs] [--format llm|json|human] [--root .]

# Composition, visual inspection, diffs & multimodal critic
pixelforge compose <parent_id> --mount <prop_id>@<anchor>[:<prop_anchor>] [--state <name>] [--frame 0] [--variant <name>] [--depth-sort z_index|iso_y] [--animate] [--animate-format gif|apng] [--strict-bounds] [--strict-perspective] [--scale 1] [--out PATH] [--sheet] [--format llm|json|human] [--root .]
pixelforge compose <ui_id_or_path> --hud [--viewport 320x200] [--backdrop <scene_id>] [--variant <name>] [--strict-bounds] [--scale 1] [--out PATH] [--sheet] [--format llm|json|human] [--root .]
pixelforge diff <asset_id> [--base HEAD] [--out .pixelforge/diffs] [--scale 1] [--variant <name>] [--summary-md <path>] [--format llm|json|human] [--root .]
pixelforge probe <asset_id> [--region x,y,w,h] [--state <name>] [--frame 0] [--layers] [--format llm|json|human] [--root .]
pixelforge analyze-ref <image_path> [--style <id>] [--size 32x32] [--trim] [--resample auto|pixel-snap|lanczos] [--dither none|bayer4|floyd-steinberg] [--dither-strength F] [--smooth] [--emit-spr] [--include-emissive] [--scaffold [--kind sprite|illustration] [--id ASSET_ID] [--out PATH] [--force]] [--format llm|json|human] [--root .]
pixelforge critic [asset_id] [--base HEAD] [--threshold 70] [--variant <name>] [--category character|iso_prop|scene|ui_tilemap|ui_hud] [--tier fast|dev] [--model <name>] [--summary-md <path>] [--format llm|json|human] [--root .]

# Multi-candidate exploration under assets/_candidates/
pixelforge candidate new <group> [--count 3] [--kind iso-prop|front-prop|character|tile-blob47|9slice|font] [--style <id>] [--out PATH] [--force] [--format llm|json|human] [--root .]
pixelforge candidate list [group] [--format llm|json|human] [--root .]
pixelforge candidate sheet <group> [--animate] [--strict-craft] [--scale N] [--variant <name>] [--columns N] [--format llm|json|human] [--root .]
pixelforge candidate promote <group> <selection...> [--dest <subdir>] [--as <final_id>] [--keep] [--force] [--format llm|json|human] [--root .]

# Introspection, diagnostics & MCP server
pixelforge inspect {style|presets|prefabs|api|assets|scenes} [target] [--presets] [--format llm|json|human] [--root .]
pixelforge doctor [--format llm|json|human] [--root .]
pixelforge mcp [--root .]
```

## Configuration

### Build Profiles (`pixelforge.toml` or `[tool.pixelforge]`)

Define default build targets and named profiles (`default`, `web-ui`, `framebuffer-ui`, or custom profiles) in `pixelforge.toml` or `[tool.pixelforge]` inside `pyproject.toml`. Explicit CLI flags always override profile fields.

### Environment Variables

Optional environment overrides declared in [`.env.example`](.env.example) (loaded via `pydantic-settings`; copy to `.env` only when overriding local defaults):

| Variable | Description | Default | Required |
| :--- | :--- | :--- | :--- |
| `PIXELFORGE_OUT_DIR` | Output directory for exported PNGs, spritesheets, manifests, and bundles | `dist` | No |
| `PIXELFORGE_SHEETS_DIR` | Directory for ephemeral `.contact.png` visual-critic sheets (git-ignored) | `.pixelforge/sheets` | No |
| `PIXELFORGE_PREVIEWS_DIR` | Directory for ephemeral `.gif`/`.apng` animated previews (git-ignored) | `.pixelforge/previews` | No |
| `PIXELFORGE_DIFFS_DIR` | Directory for ephemeral pixel-diff PNGs generated by `pixelforge diff` (git-ignored) | `.pixelforge/diffs` | No |
| `PIXELFORGE_DEFAULT_STYLE` | Optional `StylePack` ID override (`homelab-16bit` in `.env.example`; `init` defaults to `sweetie-16`) | _(unset)_ | No |
| `LLM_BASE_URL` | Optional OpenAI v1 compatible gateway URL for `pixelforge critic` | `http://127.0.0.1:3000/v1` | Only for `pixelforge critic` |
| `LLM_API_KEY` | Bearer token for the OpenAI v1 multimodal critic gateway | _(empty)_ | Only for `pixelforge critic` |
| `LLM_MODEL_FAST` | Default CI/fast multimodal model alias for `pixelforge critic --tier fast` | `fast` | No |
| `LLM_MODEL_DEEP` | Fallback reasoning model alias for `pixelforge critic --tier dev` | `deep` | No |
| `LLM_MODEL_DEV` | Optional explicit dev-tier model override for `pixelforge critic --tier dev` | _(unset)_ | No |
| `LLM_TIMEOUT_SECONDS` | HTTP timeout in seconds for multimodal critic requests | `120` | No |

## Contributing

See [`AGENTS.md`](AGENTS.md) for local setup, engineering rules, architecture boundaries, and validation commands, and [`CHANGELOG.md`](CHANGELOG.md) for release history.

## License

Released under the [GNU Affero General Public License v3.0 (AGPL-3.0-or-later)](LICENSE).
