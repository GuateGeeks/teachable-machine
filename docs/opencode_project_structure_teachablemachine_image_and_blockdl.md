# Project Structure Guide (for OpenCode)
## 1) Teachable Machine Community — `libraries/image`
Repo path: `googlecreativelab/teachablemachine-community/tree/master/libraries/image`

### What this project is for
This folder is the **Image Library** used by Google’s Teachable Machine exports. It provides a small JavaScript/TypeScript API (`tmImage`) that wraps **TensorFlow.js** to load Teachable Machine image classification models (MobileNet-based) and run predictions in the browser.

Typical usage patterns:
- Load a model from Teachable Machine export URLs (`model.json` + `metadata.json`)
- Optionally capture webcam frames
- Run classification and get a “probability per class” result

### How it’s built
This library is shipped as an NPM package and a prebuilt `dist/` bundle.

Key signals from `package.json`:
- **Package name:** `@teachablemachine/image`
- **Entry points:**  
  - `main`: `dist/index.js`  
  - `typings`: `dist/index.d.ts`
- **Peer dependency:** `@tensorflow/tfjs` pinned to `1.3.1` (important for compatibility)
- **Build toolchain:** TypeScript + Webpack 4
- **Tests:** Karma + Mocha + Chai
- **Lint:** TSLint (legacy)

### Repository layout (expected)
```
libraries/image/
  README.md
  package.json
  dist/                # built JS bundle + .d.ts typings
  src/                 # TypeScript source (core library logic)
  scripts/             # build helpers (e.g., version stamping)
  webpack.*            # bundling config (Webpack 4)
  karma.*              # unit test runner config
  tsconfig.json        # TS build settings (legacy TS ~3.6)
```

### Key concepts (mental model)
- **Model loading**: Takes Teachable Machine model URL (or local files) and uses TFJS to fetch/construct the model.
- **Metadata**: Teachable Machine exports include `metadata.json` with label names, input size, etc.
- **Prediction**: Returns a list of classes with probability scores.
- **Webcam helper**: Many Teachable Machine snippets use a webcam helper from the same library family (the library commonly provides convenience around webcam setup in examples).

### Where to start reading the code (when available)
If OpenCode needs to modify the library itself (not just consume it), start from:
- `src/index.ts` (expected module exports and public API surface)
- `src/*` files that wrap TFJS loading/prediction
- `dist/index.d.ts` for the public API contract

### Consumption paths
1) **Via script tag (CDN)**  
   Uses the global `tmImage` symbol.
2) **Via NPM**  
   `npm i @tensorflow/tfjs @teachablemachine/image`  
   `import * as tmImage from '@teachablemachine/image'`

### Practical notes for integration work
- The hard pin to TFJS `1.3.1` is a red flag for modern apps. If you plan to use newer TFJS, treat this as a compatibility project and test thoroughly.
- Build system uses older tooling (TSLint/Webpack 4/Karma). If modernizing, do it as a separate effort.

---

## 2) BlockDL
Repo URL: `https://github.com/Aryagm/blockdl`

### What this project is for
BlockDL is a **web-based visual editor** for designing deep learning models by dragging/dropping “blocks” (layers), connecting them, validating shapes, and generating code (Keras and PyTorch) from the visual graph.

It’s essentially:
- A UI for building a neural network graph visually
- A rules engine for validating connections (e.g., tensor shapes)
- A code generator that outputs runnable model code

### How it’s built (high level)
From the repository root files visible on GitHub:
- Uses **Vite** (`vite.config.ts` present)
- Written primarily in **TypeScript**
- Standard Vite app layout with `src/` and `public/`
- ESLint configured (`eslint.config.js` present)
- Multiple tsconfig files (`tsconfig.json`, `tsconfig.app.json`, `tsconfig.node.json`)
- `index.html` in the root (typical Vite)

### Repository layout (observed)
Based on the file tree shown in the repository view:
```
blockdl/
  public/              # static assets
  src/                 # application source (TypeScript)
  index.html           # Vite HTML entry
  vite.config.ts       # Vite config
  package.json         # dependencies + scripts
  package-lock.json    # npm lockfile (uses npm in docs)
  eslint.config.js     # lint rules
  tsconfig.json
  tsconfig.app.json
  tsconfig.node.json
  components.json      # often used by shadcn/ui or design-system tooling
  README.md
  LICENSE.md
  banner.png
  .gitignore
```

### Key internal subsystems (how to understand the code)
OpenCode should look for these “zones” inside `src/`:

1) **Graph/Editor Core**
   - The “canvas” or “workspace” where blocks are positioned
   - Block definitions (layer metadata, inputs/outputs)
   - Connection logic (edges, ports, constraints)

2) **Validation Engine**
   - Shape inference
   - Rules for which blocks can connect
   - Error reporting to UI (warnings, invalid edges)

3) **Code Generation**
   - Graph traversal (topological order)
   - Templates for Keras and PyTorch
   - Export formatting (copy to clipboard, download)

4) **UI Layer**
   - Components for blocks, side panels, toolbars
   - Properties panel (layer settings)
   - Modals and project management (save/load)

5) **Persistence**
   - Likely local storage or JSON export/import of graphs
   - “Project” schema versioning

### Build & run
README indicates a standard local setup:
- `npm install`
- `npm run dev`
- open `http://localhost:5173`

### Licensing note
The repository UI indicates an **AGPL-3.0** license, but the README text shown mentions MPL 2.0. Treat licensing as **AGPL-3.0 unless you verify otherwise in `LICENSE.md`** before reuse or embedding.

### How OpenCode should approach modifications
Recommended workflow for OpenCode to understand/extend BlockDL:
1) Read `README.md` for user-level features + constraints.
2) Open `src/` and find the app entry (commonly `src/main.tsx`).
3) Identify the main editor route/component.
4) Trace how a “block” is represented in state (nodes/edges/ports types).
5) Trace the code generator entry point (Keras/PyTorch exporters).
6) Extend via small, safe increments:
   - New layer: definition + validation + generator template
   - New export: output format + UI hook

---

## 3) Why this matters (for OpenCode)
These two projects are often used together in educational/ML tooling contexts:
- **Teachable Machine Image Library**: “Run a pre-trained classifier easily in the browser.”
- **BlockDL**: “Design a model architecture visually and export code.”

---

## 4) Suggested OpenCode tasks (actionable)
### For Teachable Machine Image Library
- Create an adapter module that loads a Teachable Machine image model and exposes `predict(image|videoFrame)`.
- Add a webcam capture component and wire it to the predictor.

### For BlockDL patterns
- Implement a block-based editor skeleton with nodes/edges and a JSON export format.
- Add a simple code generator (starter templates) and validation rules.

---

## 5) Limitations of this guide
This guide is based on:
- Directly visible repository file lists (BlockDL root) and README snippet shown in the repository view.
- Directly accessible `package.json` and `README.md` for Teachable Machine `libraries/image`.
Some repository pages failed to load fully in the browsing tool, so file-by-file deep dives inside BlockDL `src/` were not reliably retrievable here. The structural guidance above is therefore “high confidence at the repo root” and “best-effort for internal `src/` subsystems.”
