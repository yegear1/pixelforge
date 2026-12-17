# NOTES.md — Active Contracts and Runtime Memory

> Stores active runtime contracts (WHAT interacts with WHAT), CLI/output schemas, and critical gotchas.
> Historical architectural decisions live in [`docs/adr/decisions.md`](../docs/adr/decisions.md).

---

## How to Use this File

1. **Read before planning.** Active contracts and gotchas here take precedence over unstated defaults.
2. **Keep this file lean:** Only store ACTIVE contracts, schemas, open technical debt, and critical gotchas.
3. **Architectural decisions:** Record in [`docs/adr/decisions.md`](../docs/adr/decisions.md). Do NOT accumulate historical decisions here to prevent context bloat.
4. **CRITICAL INVARIANT:** NEVER create task-specific headings (e.g., `## [Task XX.Y] Description` or `### [Task XX.Y]`) in `NOTES.md`. Task completion history lives in `git log` and `.agent/ARCHIVE.md`. Architectural decisions live in `docs/adr/decisions.md`. In `NOTES.md`, maintain and update ONLY the live tables/lists of active contracts, interfaces, and topology.

---

## Active Contracts

### 1. Core Module & Output Contracts

Full V2 specification lives in [`docs/DESIGN_V2.md`](../docs/DESIGN_V2.md). High-level contracts:

| Interface / Artifact | Producer | Consumer | Schema / Contract | Notes |
|---|---|---|---|---|
| `StylePack` (`styles/*.style.py` + `styles/*_palette.py`) | Style Author / Agent | `pixelforge.core`, `export`, `guard` | `{ id, perspective, lighting_angle, outline_index, palette[0..254], aliases?, reflections?, ramps?, variants? }` (`PaletteFlag` includes `emissive`, `bright`, `outline`, etc.) + generated `*_palette.py` `Protocol` stub (`Asset[<Name>Palette]`) & `UniversalPalette` | Index `255` permanently reserved as `TRANSPARENT_INDEX` (binary alpha 0); `aliases` maps semantic alias names to `palette` tokens; `reflections` maps `src_token -> dst_token` for floor reflection tables (`REFL`); `ramps` maps ramp names to validated dark-to-light token tuples; `pixelforge check --sync-stubs` refreshes typed stubs |
| `Asset` Module (`assets/**/*.asset.py`) | Asset Author / Agent | `pixelforge.cli`, `export`, `guard` | `SPEC: AssetSpec` (`kind="sprite"\|"illustration"`, `frame_events?`) + `render(a: Asset) -> None` (`with a.layer(..., mode="add"\|"subtract"\|"intersect"\|"under"\|"private", mirror_y=...)`, `with a.plane` / `a.iso_plane`, `align`, `locations`/`grid_locations`/`polar_locations`, `region="last"`/`Select.LAST`, `edge_filter`/`rim_light`, `dilate`/`erode`/`sweep`, plus 1px `put`/`erase`/`spr`, `a.event()`) | Pure deterministic Python; zero `random`, zero I/O, zero raw hex, zero external images; `kind="illustration"` exempts full-bleed/dithered art from sprite-only silhouette, orphan, and `lighting_angle` guards; `assets/_candidates/<group>/*.asset.py` is excluded by default from production discovery/builds |
| `Scene` Module (`assets/**/*.scene.py`) | Scene Author / Agent | `pixelforge.cli`, `export.scene`, `guard` | `SCENE: SceneSpec` (`id`, `parent_id`, `mounts[]` of `SceneMountSpec` supporting chained `prop.anchor` mounts, `portals[]` of `ScenePortalSpec`, `depth_sort`, `strict_bounds`, `strict_perspective`, `strict_joints`) | Declarative multi-prop composition (topologically ordered with cycle detection & `kind`/`dir` joint validation) & multi-scene portal/transition graphs compiled/validated alongside `.asset.py` |
| Sprite PNG (`dist/sprites/<id>_<state>.png`) | `pixelforge.export.bundle` | Svelte 5 Game / Any Engine | 1× pixel-perfect RGBA PNG, binary alpha (`0` or `255`) | Horizontal spritesheet (`<id>_sheet.png`) when `frames > 1` |
| Emissive Mask (`dist/sprites/<id>_<state>_emissive.png`) | `pixelforge.export.bundle` | WebGL2 Bloom / Shaders | RGBA PNG containing only pixels with palette flag `emissive` | Also emits `<id>_sheet_emissive.png` when `frames > 1` |
| Indexed + LUT PNG (`<id>_<state>_idx.png`, `<style>_lut.png`) | `pixelforge.export.png` | Svelte 5 WebGL2 Palette Swap | Optional (`--lut`): R channel = palette index `0..254`, A = `0/255`, paired with `256×N` 1D LUT PNG | Enables 60 FPS runtime day/night/status swaps in WebGL2 shaders without executing `.asset.py` |
| Normal & Height Maps (`<id>_<state>_{normal,height}.png`) | `pixelforge.export.bundle` | WebGL2 Lighting / Shaders | Optional (`--normals` / `--height`): binary-alpha RGBA PNGs derived from `Plane`/`iso_box` orientations and layer depth (`_sheet_{normal,height}.png` when `frames > 1`) | Referenced in `manifest.json`, `manifest.d.ts`, and `manifest.generated.ts` (`--indexed-ts`) |
| Indexed TS Bundle (`dist/indexed/{sprites,palette,manifest}.generated.ts`) | `pixelforge.export.indexed_ts` | CPU Indexed Framebuffer (`idle-datacenter`) | Optional (`--indexed-ts` / `--indexed-ts-lazy`): RLE/base64 `Uint8Array` index buffers (`255 = transparent`, optional lazy getter decoding) + `PALETTE_HEX`, `EMISSIVE`, `BRIGHT`, `REFL` + typed manifest | Direct `Framebuffer.blit()` preserving live reactive `buildPalette32()` grading, `REFL` floor reflections, and unified WebGL2 post-processing; filtered `render`/`watch <asset_id> --indexed-ts` compiles all sibling assets of the affected `StylePack` into `dist/indexed/` to prevent partial bundle truncation |
| Engine Atlas JSON (`dist/sprites/<id>.{aseprite,texturepacker}.json`, `<id>.fnt`) | `pixelforge.export.atlas` / `core.font` | Godot / Phaser / PixiJS / Unity | Optional (`--atlas {aseprite,texturepacker,all}`): frame rects, `frameTags`/`animations` (including `event:<tag>` per-frame event tags), `slices`, `meta.image`, plus AngelCode BMFont `.fnt` for font assets under `--atlas all` | Co-located in `dist/sprites/` so `meta.image` resolves relatively without altering `manifest.json` or `--indexed-ts` |
| Animated Preview (`.pixelforge/previews/<id>_<state>.gif`) | `pixelforge.export.bundle` | Human / Agent Critic | Optional (`--animate`): looping nearest-neighbor GIF/APNG when `frames > 1` | Ephemeral QA artifact (git-ignored under `.pixelforge/`) |
| Manifest (`dist/manifest.json` + `dist/manifest.d.ts`) | `pixelforge.export.bundle` & `svelte_types` | Svelte 5 Game / Engines | `{ id, styleId, kind, width, height, states, frames, fps, files, anchors[], hitboxes[], frameMetadata?, semantics?, sha256 }` + TS `.d.ts` (`PixelForgeAssetEvent`) | Generated `.d.ts` provides strict compile-time autocomplete in Svelte 5 |
| Contact Sheet (`.pixelforge/sheets/<id>.contact.png`) | `pixelforge.export.contact_sheet` | Multimodal Agent Critic / Human | 1× dark/light + `1x`/`2x` silhouette strips (`w/b`, `b/w`) + annotated & clean zoomed panels with `(x,y)` ruler (`2px` ticks on `<= 32px`) + anchors + hitboxes + state/frame matrix + full swatches + optional `--layers` explode view + metrics | Ephemeral visual-critic artifact (git-ignored under `.pixelforge/`) |
| Candidate Sheet (`.pixelforge/sheets/<group>.candidates.contact.png`) | `pixelforge.export.candidate_sheet` / `candidate sheet` | Human / Agent Selection | Numbered cards (`[1]..[N]`), `1×` dark/light checkerboards, crisp integer-zoomed panel, multi-state/frame strips, `score_asset_deterministic` (`0–100`), coverage%, color count, and craft rule tags | Ephemeral comparative QA artifact (git-ignored under `.pixelforge/`); optional GIF previews under `.pixelforge/previews/candidates/<group>/` |
| CLI (`pixelforge`) | `pixelforge.cli.main` | Developers / AI Agents / CI | `init`, `new`, `candidate` (`new`, `list`, `sheet`, `promote`), `render` (`--layers`), `check`, `diff`, `watch` (`--serve`), `analyze-ref` (`--scaffold`, `--kind`, `--trim`, `--resample`, `--dither`, `--dither-strength`, `--smooth`, `--emit-spr`, `--include-emissive`), `compose`, `critic`, `inspect`, `probe`, `doctor`, `mcp` | Exit `0` on pass; `--format llm\|json\|human` (`--json` / `--human`, default `llm`) on `new`, `candidate`, `check`, `render`, `diff`, `compose`, `analyze-ref`, `critic`, `watch`, `inspect`, `probe`, `doctor`; `watch --serve` exposes Preview Studio with Candidates tab + `POST /api/candidates/promote`; `mcp` serves stdio MCP tools (`inspect_*`, `check_asset`, `probe_canvas`, `render_contact_sheet`, `compose_dry_run`, `diff_asset`, `analyze_ref`, `critic_asset`, `list_candidates`, `render_candidate_sheet`, `promote_candidates`); honors `PIXELFORGE_*` env vars |
| Project Build Profiles (`pixelforge.toml` / `[tool.pixelforge]`) | Project Author / `pixelforge.cli.settings` | `render`, `watch`, `check` | TOML configuration (`tomllib` + `pydantic`) defining `style`, `out`, `targets`, `variant`, `scale`, `emissive`, `indexed_ts`, `ui_css`, `ui_svelte`, `atlas` with named profiles (`default`, `web-ui`, `framebuffer-ui`) | Explicit CLI flags always override profile settings; selects canonical `web-ui` vs. `framebuffer-ui` compiler pipelines |
| Pixel UI Design-System CSS (`dist/theme.generated.css`) | `pixelforge.export.ui_css` (`--ui-css`) | `web-ui` Mode (Svelte 5 / DOM+CSS Games) | CSS custom properties (`--pf-*`) from `StylePack`, `[data-pf-variant="..."]` overrides, integer-scaled `border-image` 9-slice classes (`:hover`/`:active`/`:disabled` + `content` padding), cursor `hotspot` classes, and crisp bitmap font CSS helpers | Build-time styling tokens only; enforces integer scaling (`--pf-scale`) and single-palette closure with canvas pixels; layout/focus/input stay in runtime |
| Thin Svelte 5 UI Primitives Kit (`dist/ui-svelte/`) | `pixelforge.export.ui_svelte` (`--ui-svelte`) | Svelte 5 Consumers (`web-ui` & `framebuffer-ui`) | Zero-dependency Svelte 5 runes components (`PixelViewport`, `PixelPanel`, `PixelButton`, `PixelText`, `PixelBar`, `PixelSlot`, `PixelModal`) + `types.ts` + `bridge.ts` (`blitIndexedToCanvas`, `nineSliceClass`, `resolveSpriteUrl`) bound to `manifest.d.ts` and `theme.generated.css` | Optional starter/adapter kit; never embeds layout solvers or game state |
| UI Styleguide Sheet (`.pixelforge/sheets/<kit>_styleguide.contact.png`) | `pixelforge.export.ui_styleguide` / `new ui-kit` | Multimodal Agent Critic / Human | Single comparative `.contact.png` showcasing theme panels, button states, bars, slots, badges, cursors, icons, and bitmap font samples together | Ephemeral QA artifact (git-ignored under `.pixelforge/`) verifying cohesive UI kit readability and contrast |
| HUD / UI Screen Preview (`assets/**/*.ui.py` → `.pixelforge/sheets/<id>_hud.contact.png`) | UI Author / `pixelforge compose --hud` | Multimodal Agent Critic (`pixelforge critic`) / Human | Declarative full-screen HUD/modal preview (`UI: UiScreenSpec`, `UiElementSpec`) anchored over a target integer viewport (e.g., `320×200`) or compiled `*.scene.py` backdrop | Ephemeral build-time preview artifact for 1× legibility, text contrast, pixel-grid alignment, and HUD-to-gameplay ratio checks; never executes as runtime layout engine |

### 2. Multi-Agent Collaboration Contracts (Optional)

| Role | Interface / Channel | Responsibilities | Boundary & Invariants |
|---|---|---|---|
| **`Lead / Orchestrator`** | `.agent/TASK.md` / Interactive Prompt | Decomposes tasks, manages lifecycle, interacts with human. | Sole manager of `TASK.md` and commit log. |
| **`Worker / Implementer`** | Worktree / Target Workspace | Executes atomic changes adhering to micro-contract (`files_read`, `files_edit`, `verify`). | Restricted to `files_edit`. Adheres to DoD in `AGENTS.md`. |
| **`Reviewer / Visual Critic`** | Diffs / `.contact.png` / `pixelforge check` | Read-only inspection of guard results, diffs, and rendered contact sheets/GIFs. | Read-only; reports structured Pass/Fail and exact coordinate or parametric fixes. |

---

## Gotchas & Pitfalls

- **Transparent Index Sentinel (`255`):** Never allocate palette color index `255` in any `StylePack`; `IndexedSurface` treats `255` as transparent (`alpha = 0`) across all drawing, blitting, masking, and outline ops.
- **Keep Emissive Tokens Separate from Paint Tokens:** Never reuse an `emissive`-flagged token (like `SOLAR_L`, `LED_C`, or `VISOR_C`) for non-glowing painted surfaces (like blue keycaps, badges, or `WINDOW_SKY`), or they will bleed into WebGL2 bloom masks.
- **Avoid Pure-Python Per-Pixel Loops in Large Assets:** Prefer vectorized core primitives (`plane.rect`, `iso_box`, `dither`, `scatter`, `spr`) backed by `numpy.ndarray(uint8)` so renders stay `< 40 ms`.
- **Git Hygiene for Scratch Visuals:** Contact sheets (`.pixelforge/sheets/`), diffs (`.pixelforge/diffs/`), animated previews (`.pixelforge/previews/`), and reference photos MUST stay untracked (`.pixelforge/` is git-ignored). Never commit third-party reference photos.
- **No Browser Required for Asset Compilation:** Keep compilation 100% headless in Python (`numpy` + `Pillow`). Live preview in Svelte 5 uses `pixelforge watch --out <svelte-app>/static/sprites` (or `--indexed-ts --out <svelte-app>/src/lib/gfx/generated` for CPU indexed framebuffers).
- **Single-Source 64-Color Palette Alignment (`idle-datacenter`):** When targeting `--indexed-ts`, `StylePack` indices (`0..63`), `emissive`, `bright`, and `reflections` (`REFL`) are the canonical source of truth exported into `palette.generated.ts` so the compiler and game framebuffer never drift.
- **Pixel UI Build-Time Boundary & Integer Scaling (`web-ui` vs. `framebuffer-ui`):** `pixelforge` compiles visual UI assets, fonts, tokens (`theme.generated.css`), guards, and HUD previews only—never runtime layout solvers, focus/ARIA state, or input loops. Both `web-ui` (Hybrid DOM+CSS) and `framebuffer-ui` (100% Indexed Framebuffer) MUST scale raster UI and 9-slice borders strictly by positive integers (`scale ∈ ℤ⁺`, nearest-neighbor `image-rendering: pixelated`) from the active `StylePack` palette.

---

## Deliberate Technical Debt

_None currently open._
