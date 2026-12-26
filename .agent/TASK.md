# TASK.md — Current Task and Roadmap

> WHAT to do now. Detailed history lives in `git log` and `.agent/ARCHIVE.md`.
> User requests during conversation take precedence — report discrepancies before acting.
> Full V2 specification: [`docs/DESIGN_V2.md`](../docs/DESIGN_V2.md).

---

## Active Task

*(Idle — awaiting the next task.)*

---

## Completed Tasks Log

_Archived under `v0.2.0` and `v0.3.0` in [`.agent/ARCHIVE.md`](ARCHIVE.md)._

| Task | Title | Commit(s) | Date |
|---|---|---|---|
| [83.4] | Non-destructive `--preview-scale` flag in `pixelforge render` | `eb11d4e` | 2026-12-17 |
| [83.3] | First-class `kind="illustration"` contract in `AssetSpec` (+ ADR) | `6a5ffa2` | 2026-12-17 |
| [83.2] | `only_colors` parity on `dither()` | `853e8cd` | 2026-12-17 |
| [83.1] | Graceful `BrokenPipeError` handling in the CLI | `1edc7b4` | 2026-12-17 |
| [82.1] | Sync `inspect api`, Documentation & Pilot Verification | `1bc78ed` | 2026-12-17 |
| [81.1] | Chained Mounts (`prop.anchor`) & Typed `Joint` Validation (`kind`/`dir`) in `.scene.py` | `cdb82a5` | 2026-12-17 |
| [80.1] | Morphology (`dilate` / `erode`) & Discrete 2D `sweep` Along Curves | `11c909e` | 2026-12-17 |
| [79.1] | Region & Edge Selectors (`last_mask` / `Select.LAST` & directional `edge_filter` / `rim_light`) | `00580aa` | 2026-12-17 |
| [78.1] | Declarative Alignment (`align`) & Spatial Distributors (`locations`, `grid_locations`, `polar_locations`) | `239f9eb` | 2026-12-17 |
| [77.1] | Native Isometric Planes & Subplanes (`iso_plane`, `subplane`, `offset`, `mirror_u/v`) | `af40148` | 2026-12-17 |
| [76.1] | Compositional Layer Modes (`mode="add" \| "subtract" \| "intersect" \| "under" \| "private"`) & `mirror_y` | `50aaecb` | 2026-12-17 |
| [75.1] | Pilot Showcase Assets & Visual Verification (`cozy_room_iso`, `cozy_hut_iso`, `cozy_train_iso`) | `087bb70` | 2026-11-28 |
| [74.1] | Chibi Character Proportions, Seated/Lounging Poses & Cozy Micro-Props (`iso_beanbag`, `iso_curtain`, `iso_wall_guitar`) | `32585f9` | 2026-11-28 |
| [73.1] | Round Room & Vehicle Cutaway Shells (`iso_round_room_shell`, `iso_vehicle_shell`, `iso_railway_track`) | `890046a` | 2026-11-28 |
| [72.1] | Curved & Conical Isometric Primitives (`iso_cone`, `iso_arch_extrude`) | `46282a0` | 2026-11-28 |
| [71.1] | Physical Cutaway Slab Thickness in `iso_room_shell` (`wall_thickness`, `floor_thickness`, normal/height propagation) | `0b53f14` | 2026-11-28 |
| [70.1] | Cozy-32 Palette Preset & Selective Outline (`selective_outline`) | `7c64bf3` | 2026-11-28 |
| [69.1] | Multi-Candidate Asset Workflow (`_candidates/`, `pixelforge candidate`, Studio & MCP) | `7518d1d` | 2026-11-28 |
| [68.1] | Thin Runtime UI Primitives Kit (`--ui-svelte` / Typed Svelte 5 & Canvas Bridge) | `bc9b4c5` | 2026-11-27 |
| [67.1] | Preview Studio UI Playground (`watch --serve`: 9-Slice Live Resizer & Bitmap Font Tester) | `31e9bcf` | 2026-11-27 |
| [66.1] | HUD / UI Screen Composition & Visual Critic Loop (`*.ui.py` / `compose --hud`) | `1e31ecf` | 2026-11-27 |
| [65.1] | Pixel UI Design-System Exporter (`--ui-css`: `theme.generated.css`, 9-Slice Utilities & Cursors) | `ec17283` | 2026-11-27 |
| [64.1] | Deterministic UI Quality Guards in `pixelforge check` | `33fc1a2` | 2026-11-27 |
| [63.1] | Cohesive UI Theme Kit Generator (`pixelforge new ui-kit`) & UI Styleguide Sheet | `1ba516e` | 2026-11-27 |
| [62.1] | Production Bitmap Fonts: PT-BR/Latin-1, Proportional Metrics, Title Presets & Native Outline | `e2a87b8` | 2026-11-27 |
| [61.1] | Multi-Genre Pixel Icon Packs (`ui_icons_core`, `ui_icons_rpg`, `ui_icons_tech`) | `b4dbe96` | 2026-11-27 |
| [60.1] | Complete Game UI Controls Library (`prefabs/ui/`) | `6cf6be0` | 2026-11-27 |
| [59.1] | Auto-Synced `NineSliceMargins` & `content` Hitbox Emission for UI Primitives | `bcb1462` | 2026-11-27 |
| [58.1] | Zero-Boilerplate `UiPalette.from_style()` & StylePack UI Semantic Mapping | `b880eee` | 2026-11-27 |
| [57.1] | Project Build Profiles (`pixelforge.toml` / `[tool.pixelforge]`) | `d5e9c56` | 2026-11-27 |
| [56.1] | Pixel UI Rendering Modes ADR & Build-Time Boundary Contract | `30be435` | 2026-11-27 |
| [55.1] | Exterior Prefab Kit (`src/pixelforge/core/prefabs/exterior/`) | `a1f7ca0` | 2026-11-27 |
| [54.1] | Modularize Domain-Specific Skill References (`create-pixel-asset`) | `238ca49` | 2026-11-27 |
| [53.1] | Silhouette-First Authoring Skill Protocol & Reproducible Agent Eval Benchmark | `a8908b8` | 2026-11-26 |
| [52.1] | Perceptual Reference Pipeline (`analyze-ref` OKLab, `--trim`, `--emit-spr`) | `dbf2630` | 2026-11-26 |
| [51.1] | Deterministic Pixel-Art Craft Lints in `pixelforge check` | `52ad1d8` | 2026-11-26 |
| [50.1] | Layer Alpha-Lock (`clip="opaque"`) & Organic Pixel Primitives | `a25f3c7` | 2026-11-26 |
| [49.1] | First-Class Color Ramps (`StylePack.ramps`) & Directional Volume Shading | `51dd689` | 2026-11-26 |
| [48.1] | Category-Aware 5-Axis Visual Critic (`pixelforge critic` & `blind-critic` Alignment) | `7cacf39` | 2026-11-26 |
| [47.1] | Upgraded Diagnostic Contact Sheet & Enriched MCP Visual Loop | `e3a4747` | 2026-11-26 |
| [46.1] | Native Stdio MCP Server (`pixelforge mcp`) | `3fb1ab4` | 2026-11-26 |
| [45.1] | Environment Health Check (`pixelforge doctor`) & Blind Visual Critic Skill | `e7be5d2` | 2026-11-26 |
| [44.1] | Batch Pack Contact Sheet (`pixelforge render --pack-sheet`) | `e06b7fb` | 2026-11-26 |
| [43.1] | Zero-Reference Asset, Scene & Style Scaffolders (`pixelforge new`) | `ecfc95c` | 2026-11-26 |
| [42.1] | Exact Pixel & Layer Diagnostics (`pixelforge probe`) | `16591e6` | 2026-11-26 |
| [41.1] | Core Drawing API Introspection (`pixelforge inspect api`) | `4a561c9` | 2026-11-26 |
| [40.1] | Spatial Ergonomics Guards & Snapped Furniture Sets | `e2e6ff4` | 2026-11-26 |
| [39.1] | Multi-Room Portal Prefab, Real Scene World Graph & Window Prefabs | `08bdbc7` | 2026-11-26 |
| [38.3] | Multi-Genre Preset Showcase & Guard Verification | `304fc34` | 2026-11-26 |
| [38.2] | Semantic Palette Aliases & `UniversalPalette` Protocol | `0d03ff8` | 2026-11-26 |
| [38.1] | Dynamic `default_style` Resolution & Built-In StylePack Presets (`pixelforge init --style`) | `0c4d5e7` | 2026-11-26 |
| [90.5] | Decompose Remaining Dense Modules (`export/scene.py`, `core/prefabs/details.py`, `core/builder.py`, `cli/watch_cmd.py`) | `5bfea27` | 2026-11-26 |
| [37.1] | AI Ergonomics (`analyze-ref --scaffold` & Multi-Scene World Graph) | `43d3adb` | 2026-11-26 |
| [36.1] | Typed Frame Events & Audio Cues (`frameMetadata.events`) | `2cfcf42` | 2026-11-26 |
| [35.1] | First-Class Bitmap Fonts & Pixel Text Atlas | `14747b9` | 2026-11-26 |
| [34.1] | Derived Lighting & Surface Maps (`_normal.png` & `_height.png`) | `b8659fc` | 2026-11-26 |
| [33.1] | Derived Gameplay Semantics (`collision_grid`, `walkable_mask`, `y_sort_pivot` & `interact_zones`) | `98fc73c` | 2026-11-26 |
| [32.2] | External Repository Consumption & Packaging Ergonomics | `6c7b4ba` | 2026-11-26 |
| [32.1] | Lightweight Local Preview Studio (`pixelforge watch --serve`) | `86578ce` | 2026-11-26 |
| [31.2] | Scene-Aware `pixelforge critic`, Enriched `diff` Metrics & PR Summary Mode | `1eb9ef4` | 2026-11-26 |
| [31.1] | Deterministic Scene Ergonomics Guards in `pixelforge check` | `be22749` | 2026-11-26 |
| [30.1] | Second Reference `StylePack` & Style-Agnosticism Verification | `a4f1f9f` | 2026-11-26 |
| [29.1] | Tilemaps & Deterministic Autotiling (16-Tile / 47-Tile Blob) | `719b8ab` | 2026-11-26 |
| [28.1] | UI Pixel Art Primitives & 9-Slice Export (`nine_slice`) | `a4ba768` | 2026-11-26 |
| [27.1] | Modular Characters, Avatars & Part-Based Animation Kits | `a943cd9` | 2026-11-26 |
| [26.3] | Typed StylePack Palette Stubs & Emissive-Bleed Diagnostics | `ac6b1d1` | 2026-11-26 |
| [26.2] | Agent Introspection CLI (`pixelforge inspect`) & Modular Skill | `4a49910` | 2026-11-26 |
| [26.1] | LLM-First CLI Output by Default (`--format llm\|json\|human`) | `6cd0ce7` | 2026-11-26 |
| [25.1] | Post-v0.3.0 Hygiene, Public Re-Exports & Fuzzy Lookup Diagnostics | `e0ea838` | 2026-11-26 |

---

## Backlog (Upcoming, in priority order)

### Track N — `build123d` Compositional Geometry & Assembly Parity
_All Track N items promoted or completed._

### Track M — Cozy Isometric Dioramas, Curved Cutaways & Chibi Poses
_All Track M items promoted or completed._

### Track J — Pixel UI Architecture, Build Profiles & Core Foundations
_All Track J items promoted or completed._

### Track K — Complete Pixel UI Controls, Multi-Genre Icons & PT-BR Typography
_All Track K items promoted or completed._

### Track L — UI Guards, Design-System Export, HUD Critic & Runtime Bridge
_All Track L items promoted or completed._

### Track I — Exterior & Domain Authoring
_All Track I items promoted or completed._

### Track H — Agent Visual Assertiveness & Pixel-Art Craft
_All Track H items promoted or completed._

### Track G — Agent QoL & Developer Ergonomics
_All Track G items promoted or completed._

### Track F — Generic Multi-Game Palette & Preset System
_All Track F items promoted or completed._

### Track C — Deterministic Spatial Guards & Visual Critic Loop
_All Track C items promoted or completed._

### Track D — Consumption Experience & Distribution
_All Track D items promoted or completed._

### Track E — Gameplay Semantics, Derived Maps & AI Ergonomics
_All Track E items promoted or completed._

### Refactoring
_All Refactoring items promoted or completed._

---

## Release / Cycle Wrap-up (Not the next task)

Release/tag only with explicit human request. When triggered, the ID is `[99.1]`. Do not number feature, hygiene, or CI tasks as `99.x`. Do not calculate next task ID from this section.

---

## Future Backlog / Ideas (Unprioritized)

_None currently queued (all items promoted to the active cycle above)._
