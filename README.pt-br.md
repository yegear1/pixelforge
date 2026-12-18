# pixelforge

Compilador determinístico e composicional de pixel art indexada em Python (estilo `build123d`), CLI/SDK e cadeia de crítica visual multimodal para gerar PNGs com alpha binário, spritesheets animados, mapas emissivos/normal/height, kits de pixel UI, manifestos tipados para Svelte 5 e pacotes de framebuffer `Uint8Array` sem mixels.

**[English](README.md)** | **[Português (Brasil)](README.pt-br.md)**

[![CI](https://github.com/yegear1/pixelforge/actions/workflows/ci.yml/badge.svg)](https://github.com/yegear1/pixelforge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yegear1/pixelforge)](https://github.com/yegear1/pixelforge/releases)
[![Licença: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Python >= 3.14](https://img.shields.io/badge/Python-%3E%3D3.14_(uv)-3776AB.svg)](pyproject.toml)

---

## Recursos

- **API composicional estilo `build123d` e kits de prefabs:** Gerenciadores de contexto (`with a.layer(...)`, `with a.plane(...)`) com contorno automático e seletivo (`sel_out`, `selective_outline`), recorte com alpha-lock, primitivas isométricas `2:1` (`iso_box`, `iso_cone`, `iso_arch_extrude`, `iso_room_shell`, `iso_round_room_shell`, `iso_vehicle_shell`), prefabs reutilizáveis de interiores/exteriores/UI e escapes cirúrgicos de 1px (`put`, `erase`, `spr`).
- **Framebuffer indexado `numpy` `uint8` sem mixels:** Superfícies em coordenadas inteiras mapeiam os índices `0..254` para tokens semânticos de `StylePack`, reservando `255` permanentemente para alpha binário (`0`).
- **Paletas semânticas, presets e trocas por LUT:** Inclui 9 presets embutidos de `StylePack` (`sweetie-16`, `cozy-32`, `cozy-pastel`, `endesga-32`, `homelab-16bit`, `topdown-rpg`, `scifi-neon`, `retro-pocket-4`, `ink-1bit`) com flags de material, rampas de cor, tabelas de reflexão e trocas sem perdas de estado/variante.
- **Exportação headless multi-alvo:** Compila PNGs com alpha binário, spritesheets horizontais, máscaras emissivas, texturas 1D `--lut`, mapas `--normals`/`--height`, atlas Aseprite/TexturePacker/BMFont, `manifest.json` + `manifest.d.ts` para Svelte 5, pacotes `--indexed-ts` (`Uint8Array` RLE/base64), `--ui-css` (`theme.generated.css`) e primitivas `--ui-svelte`.
- **Cenas, tilemaps, kits de UI e prévias de HUD:** Suporta cenas declarativas multi-prop (`*.scene.py`), autotilers de 16/47 tiles, gerador de kits de UI (`new ui-kit` com 4 temas), fontes bitmap proporcionais Latin-1 e prévias de HUD em viewport completo (`*.ui.py` via `compose --hud`).
- **Crítica visual multimodal e fluxo de candidatos:** Gera folhas diagnósticas `.contact.png`, prévias `.gif`/`.apng`, diffs de pixel contra o Git (`diff`), inspeção de fatias/camadas (`probe`), comparação multi-variante (`candidate`), Preview Studio local (`watch --serve`), crítico multimodal OpenAI v1 (`critic`) e servidor MCP stdio nativo (`mcp`).
- **Suíte de guards AST + runtime (`pixelforge check`):** Bloqueia aleatoriedade não determinística, imports raster externos, literais `#rrggbb`, I/O/`eval`, alpha intermediário e pixels fora da paleta, além de validar lints de pixel art, ergonomia de cenas/UI e sincronização de stubs tipados de paleta.

## Arquitetura

```mermaid
flowchart LR
    Style["StylePack (*.style.py)"] --> Author["Módulo de Asset / Cena / UI (*.asset.py, *.scene.py, *.ui.py)"]
    Author --> Guard["Guards AST + Runtime (pixelforge check)"]
    Author --> Core["pixelforge.core (numpy uint8, Layer, Plane, Iso, Prefabs)"]
    Core --> QA["Contact Sheets (.contact.png), GIF/APNG e Studio (watch --serve)"]
    QA --> Critic["Crítico Visual (Humano, Agente MCP ou pixelforge critic)"]
    Critic -->|"Correções por Coordenada"| Author
    Core --> Export["pixelforge.export (PNG, Emissive, LUT, Normal/Height, Atlas, Indexed-TS, UI CSS/Svelte)"]
    Export --> Consumer["Engine / App Svelte 5 (manifest.d.ts / Framebuffer / WebGL2)"]
```

Consulte [`docs/DESIGN_V2.md`](docs/DESIGN_V2.md) para os contratos completos do compilador e [`docs/adr/decisions.md`](docs/adr/decisions.md) para o histórico de decisões arquiteturais.

## Instalação

Requer Python `>= 3.14` e [`uv`](https://docs.astral.sh/uv/).

```bash
# Instalar globalmente como ferramenta CLI isolada do uv
uv tool install git+https://github.com/yegear1/pixelforge.git

# Ou executar de forma efêmera sem instalação global
uvx --from git+https://github.com/yegear1/pixelforge.git pixelforge --help

# Ou adicionar como dependência de desenvolvimento em um projeto consumidor
uv add --dev "pixelforge @ git+https://github.com/yegear1/pixelforge.git"
```

Passe `--root <caminho>` em qualquer comando para resolver `styles/`, `assets/`, `pixelforge.toml`, `.env`, `dist/` e `.pixelforge/` a partir de um repositório consumidor externo.

## Uso

### Fluxo de Projeto

```bash
# Inicializar um projeto com um preset embutido de StylePack (padrão: sweetie-16)
pixelforge init --style cozy-32 --root /caminho/para/repo-jogo

# Criar um asset ou um kit de pixel UI temático e sincronizar os stubs tipados de paleta
pixelforge new asset terminal_desk --kind iso-prop --root /caminho/para/repo-jogo
pixelforge new ui-kit hud --theme pixel_chamfer --root /caminho/para/repo-jogo
pixelforge check --sync-stubs --root /caminho/para/repo-jogo

# Compilar sprites, manifestos e folhas diagnósticas de contato
pixelforge render --emissive --lut --sheet --root /caminho/para/repo-jogo

# Recompilar automaticamente e abrir o Preview Studio local (http://127.0.0.1:4173)
pixelforge watch --out static/sprites --serve --root /caminho/para/repo-jogo
```

### Escolhendo o Fluxo de Criação

| Caso de Uso | Fluxo | Padrão de Comando |
| :--- | :--- | :--- |
| Props, móveis, itens, ícones, tiles e sprites animados | **Procedural CAD** (`Layer`/`Plane`/`iso_box`/`spr`) | `pixelforge new asset <id> --kind iso-prop` → editar `.asset.py` → `check --strict-craft` |
| Explorar 2–4 variações visuais antes de escolher | **Multi-Candidato** (`assets/_candidates/`) | `pixelforge candidate new <grupo> --count 3` → `candidate sheet` → `candidate promote` |
| Salas com vários props, dioramas e HUDs | **Composição de Cena / UI** (`*.scene.py` / `*.ui.py`) | `pixelforge new scene <id>` / `new ui-kit <nome>` → `pixelforge compose` |
| Retratos, cutscenes e importação de pixel-art externa/IA | **Híbrido Pixel-Snap** (`kind="illustration"`) | `pixelforge analyze-ref <img.png> --size 256x192 --resample auto --dither none --emit-spr --scaffold --kind illustration --out assets/` |
| Conversão retrô VGA de foto ou guia de proporção | **Referência Direta** (`lanczos` + dither) | `pixelforge analyze-ref <foto.png> --size 256x192 --resample lanczos --smooth --dither floyd-steinberg --dither-strength 0.35 --emit-spr --scaffold --kind illustration` |

### Integração com Svelte 5

- **Fluxo Padrão PNG + WebGL2 (perfil `web-ui`):** Execute `pixelforge render --profile web-ui --emissive --lut --ui-svelte` (ou `pixelforge watch --out ../my-svelte-game/static/sprites`) para emitir `manifest.json`, `manifest.d.ts`, `theme.generated.css` (tokens `--pf-*`, classes 9-slice com escala inteira e hotspots de cursor) e primitivas Svelte 5 runes sem dependências externas em `ui-svelte/`.
- **Fluxo Framebuffer Indexado em CPU (perfil `framebuffer-ui` / `--indexed-ts`):** Execute `pixelforge render --profile framebuffer-ui` (ou `--indexed-ts-lazy`) para gerar `dist/indexed/palette.generated.ts` (`PALETTE_HEX`, `EMISSIVE`, `BRIGHT`, `REFL`), `dist/indexed/sprites.generated.ts` (buffers `Uint8Array` em RLE/base64 com `255 = transparente`) e `dist/indexed/manifest.generated.ts`. Execuções filtradas para um único asset com `--indexed-ts` ainda incluem os assets irmãos do `StylePack` ativo para nunca truncar o pacote TypeScript.

### Referência da CLI

Todos os comandos de diagnóstico usam saída compacta orientada a LLMs por padrão (`--format llm|json|human`, aliases `--json` e `--human`).

```bash
# Inicialização de projeto e scaffolding de módulos
pixelforge init [--style sweetie-16] [--force] [--root .]
pixelforge new {asset|scene|style|ui-kit} <name> [--kind iso-prop|front-prop|character|tile-blob47|9slice|font] [--parent <asset_id>] [--from-preset <preset_id>] [--theme pixel_chamfer|rpg_wood|flat_crt|minimal_1bit] [--no-sheet] [--style <id>] [--out PATH] [--force] [--format llm|json|human] [--root .]

# Compilação, hot-reload e validação
pixelforge render [asset_id] [--profile <name>] [--out dist] [--sheet] [--layers] [--pack-sheet] [--dir <subdir>] [--pack <style_id>] [--ids <a,b>] [--animate] [--animate-format gif|apng] [--emissive|--no-emissive] [--lut] [--normals] [--height] [--indexed-ts] [--indexed-ts-lazy] [--ui-css|--no-ui-css] [--ui-svelte|--no-ui-svelte] [--atlas aseprite|texturepacker|all] [--scale 1] [--preview-scale N] [--variant <name>] [--format llm|json|human] [--root .]
pixelforge watch [asset_id] [--profile <name>] [--out dist] [--sheet] [--emissive|--no-emissive] [--lut] [--normals] [--height] [--indexed-ts] [--indexed-ts-lazy] [--ui-css|--no-ui-css] [--ui-svelte|--no-ui-svelte] [--atlas aseprite|texturepacker|all] [--scale 1] [--variant <name>] [--interval 0.5] [--max-cycles N] [--serve] [--host 127.0.0.1] [--port 4173] [--format llm|json|human] [--root .]
pixelforge check [asset_id] [--profile <name>] [--strict-orphans] [--strict-craft] [--sync-stubs] [--format llm|json|human] [--root .]

# Composição, inspeção visual, diffs e crítico multimodal
pixelforge compose <parent_id> --mount <prop_id>@<anchor>[:<prop_anchor>] [--state <name>] [--frame 0] [--variant <name>] [--depth-sort z_index|iso_y] [--animate] [--animate-format gif|apng] [--strict-bounds] [--strict-perspective] [--scale 1] [--out PATH] [--sheet] [--format llm|json|human] [--root .]
pixelforge compose <ui_id_or_path> --hud [--viewport 320x200] [--backdrop <scene_id>] [--variant <name>] [--strict-bounds] [--scale 1] [--out PATH] [--sheet] [--format llm|json|human] [--root .]
pixelforge diff <asset_id> [--base HEAD] [--out .pixelforge/diffs] [--scale 1] [--variant <name>] [--summary-md <path>] [--format llm|json|human] [--root .]
pixelforge probe <asset_id> [--region x,y,w,h] [--state <name>] [--frame 0] [--layers] [--format llm|json|human] [--root .]
pixelforge analyze-ref <image_path> [--style <id>] [--size 32x32] [--trim] [--resample auto|pixel-snap|lanczos] [--dither none|bayer4|floyd-steinberg] [--dither-strength F] [--smooth] [--emit-spr] [--include-emissive] [--scaffold [--kind sprite|illustration] [--id ASSET_ID] [--out PATH] [--force]] [--format llm|json|human] [--root .]
pixelforge critic [asset_id] [--base HEAD] [--threshold 70] [--variant <name>] [--category character|iso_prop|scene|ui_tilemap|ui_hud] [--tier fast|dev] [--model <name>] [--summary-md <path>] [--format llm|json|human] [--root .]

# Exploração multi-candidato em assets/_candidates/
pixelforge candidate new <group> [--count 3] [--kind iso-prop|front-prop|character|tile-blob47|9slice|font] [--style <id>] [--out PATH] [--force] [--format llm|json|human] [--root .]
pixelforge candidate list [group] [--format llm|json|human] [--root .]
pixelforge candidate sheet <group> [--animate] [--strict-craft] [--scale N] [--variant <name>] [--columns N] [--format llm|json|human] [--root .]
pixelforge candidate promote <group> <selection...> [--dest <subdir>] [--as <final_id>] [--keep] [--force] [--format llm|json|human] [--root .]

# Introspecção, diagnóstico e servidor MCP
pixelforge inspect {style|presets|prefabs|api|assets|scenes} [target] [--presets] [--format llm|json|human] [--root .]
pixelforge doctor [--format llm|json|human] [--root .]
pixelforge mcp [--root .]
```

## Configuração

### Perfis de Build (`pixelforge.toml` ou `[tool.pixelforge]`)

Defina alvos padrão e perfis nomeados (`default`, `web-ui`, `framebuffer-ui` ou perfis customizados) em `pixelforge.toml` ou em `[tool.pixelforge]` no `pyproject.toml`. Flags explícitas da CLI sempre sobrescrevem o perfil.

### Variáveis de Ambiente

Sobrescritas opcionais declaradas em [`.env.example`](.env.example) (carregadas via `pydantic-settings`; copie para `.env` apenas ao sobrescrever padrões locais):

| Variável | Descrição | Padrão | Obrigatória |
| :--- | :--- | :--- | :--- |
| `PIXELFORGE_OUT_DIR` | Diretório de saída para PNGs exportados, spritesheets, manifestos e pacotes | `dist` | Não |
| `PIXELFORGE_SHEETS_DIR` | Diretório de folhas efêmeras `.contact.png` de crítica visual (ignorado no Git) | `.pixelforge/sheets` | Não |
| `PIXELFORGE_PREVIEWS_DIR` | Diretório de prévias animadas efêmeras `.gif`/`.apng` (ignorado no Git) | `.pixelforge/previews` | Não |
| `PIXELFORGE_DIFFS_DIR` | Diretório de PNGs efêmeros de diff gerados por `pixelforge diff` (ignorado no Git) | `.pixelforge/diffs` | Não |
| `PIXELFORGE_DEFAULT_STYLE` | Override opcional de ID de `StylePack` (`homelab-16bit` no `.env.example`; `init` usa `sweetie-16`) | _(não definido)_ | Não |
| `LLM_BASE_URL` | URL opcional de gateway compatível com OpenAI v1 para `pixelforge critic` | `http://127.0.0.1:3000/v1` | Apenas para `pixelforge critic` |
| `LLM_API_KEY` | Token Bearer para o gateway multimodal OpenAI v1 | _(vazio)_ | Apenas para `pixelforge critic` |
| `LLM_MODEL_FAST` | Alias padrão de modelo rápido/CI para `pixelforge critic --tier fast` | `fast` | Não |
| `LLM_MODEL_DEEP` | Alias de fallback de raciocínio para `pixelforge critic --tier dev` | `deep` | Não |
| `LLM_MODEL_DEV` | Override opcional de modelo para `pixelforge critic --tier dev` | _(não definido)_ | Não |
| `LLM_TIMEOUT_SECONDS` | Timeout HTTP em segundos para chamadas do crítico multimodal | `120` | Não |

## Contribuição

Consulte [`AGENTS.md`](AGENTS.md) para configuração local, regras de engenharia, limites arquiteturais e comandos de validação, e [`CHANGELOG.md`](CHANGELOG.md) para o histórico de versões.

## Licença

Distribuído sob a [Licença Pública Geral Affero GNU v3.0 (AGPL-3.0-or-later)](LICENSE).
