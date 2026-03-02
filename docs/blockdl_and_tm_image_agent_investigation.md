# BlockDL + Teachable Machine Image Library Investigation (Agent Guide)

## 1) Purpose
This document is a practical, code-level investigation of:

- `blockdl/`
- `teachablemachine-community/libraries/image/`

It is designed so an autonomous coding agent can quickly understand architecture, APIs, extension points, and common pitfalls without re-discovering the whole codebase.

## 2) Scope and Snapshot

- Workspace root: `/home/adawolfs/projects/guategeeks-teachable-machine`
- Investigated targets:
  - `blockdl`
  - `teachablemachine-community/libraries/image`
- This guide is based on local source in the current workspace, not remote GitHub state.

Important local repo-state note seen during investigation:

- `blockdl/LICENSE.md` is currently deleted in local git state.
- `teachablemachine-community/LICENSE.txt` is currently deleted in local git state.

These were pre-existing and intentionally not changed here.

---

## 3) Project A: `blockdl` Deep Dive

### 3.1 What it is
BlockDL is a browser-based visual neural network editor:

- Drag/drop layers and templates onto a React Flow canvas.
- Connect layers as a DAG.
- Validate graph and tensor-shape compatibility.
- Generate Python code for:
  - Keras (Sequential or Functional API)
  - PyTorch (beta path)

### 3.2 Stack and Tooling

- Runtime: React 19 + TypeScript + Vite
- Graph UI: `@xyflow/react`
- State: `zustand`
- Graph algorithms: `graphlib`
- UI primitives: Radix + shadcn style components
- Styling: Tailwind CSS v4
- Code viewer: CodeMirror (`@uiw/react-codemirror`)
- Lint/build:
  - `npm run dev`
  - `npm run build`
  - `npm run lint`

### 3.3 Key files and ownership map

- App shell and composition:
  - `blockdl/src/App.tsx`
  - `blockdl/src/components/AppShell.tsx`
  - `blockdl/src/components/AppHeader.tsx`
- Editor canvas:
  - `blockdl/src/components/CanvasEditor.tsx`
  - `blockdl/src/components/LayerNode.tsx`
  - `blockdl/src/components/DeletableEdge.tsx`
  - `blockdl/src/components/CopyPasteControls.tsx`
  - `blockdl/src/components/UndoRedoControls.tsx`
- Palette/templates:
  - `blockdl/src/components/BlockPalette.tsx`
  - `blockdl/src/lib/templates/index.ts`
- State and graph logic:
  - `blockdl/src/lib/flow-store.ts`
  - `blockdl/src/lib/dag-parser.ts`
  - `blockdl/src/lib/shape-computation.ts`
- Layer system:
  - `blockdl/src/lib/layer-definitions.ts`
  - `blockdl/src/lib/layers/parameters.ts`
  - `blockdl/src/lib/layers/validation.ts`
  - `blockdl/src/lib/layer-display.ts`
  - `blockdl/src/lib/categories.ts`
- Code generation:
  - `blockdl/src/lib/code-generation.ts`

### 3.4 Runtime architecture

1. `App.tsx` boots the app and initializes history in `useFlowStore`.
2. `AppShell` renders three persistent panels:
   - left: `BlockPalette`
   - center: `CanvasEditor`
   - right: `CodeViewer`
3. `CanvasEditor` manages drag/drop and React Flow events, while `useFlowStore` owns canonical nodes/edges.
4. `flow-store` schedules debounced shape validation after graph changes.
5. `CodeViewer` listens to nodes/edges and regenerates Python code on each change.

### 3.5 Graph and state model

`useFlowStore` state includes:

- `nodes: Node[]`
- `edges: Edge[]`
- undo/redo history stack
- copy/paste buffers for selected subgraphs
- shape error state pushed into node `data`:
  - `hasShapeError`
  - `shapeErrorMessage`

Important behavior:

- Shape updates are debounced (`100ms`).
- History size max is `10` (in active store).
- Keyboard deletion of nodes via Delete/Backspace is blocked globally in canvas to avoid accidental deletes; users delete via node trash button and edge hover delete.
- Copy/paste uses selected nodes + internal edges, remaps IDs, and pastes near viewport center.

### 3.6 DAG parser behavior (`dag-parser.ts`)

`parseGraphToDAG(nodes, edges)`:

- Builds directed graph with `graphlib`.
- Validates:
  - at least one source node (in-degree 0)
  - at least one sink node (out-degree 0)
  - acyclic graph
- Topologically sorts nodes and assigns deterministic variable names by layer type:
  - first `dense` => `dense`
  - second `dense` => `dense_1`

Agent caveat:

- Validation text says "must have at least one Input layer" / "Output layer", but implementation checks only graph topology, not explicit layer type names.

### 3.7 Shape validation pipeline

Pipeline:

1. Resolve input shape from first `Input` node using its layer definition.
2. Parse graph to DAG.
3. For each node in topo order:
   - gather parent shapes
   - call layer definition `validateInputs(...)`
   - call layer definition `computeShape(...)`
4. Map errors back to nodes in store.

Core files:

- `shape-computation.ts`
- `layer-definitions.ts` (`validateInputs` + `computeShape` per layer)

### 3.8 Layer definition system (single source of truth)

`layer-definitions.ts` is the heart of BlockDL:

- metadata:
  - category
  - icon
  - description
  - optional performance metadata
- parameters:
  - field type, default, min/max/pattern, options, conditional visibility
- input validation rules
- shape computation rules
- code generation for frameworks:
  - `generateCode.keras`
  - optional `generateCode.pytorch`

Layer types currently defined:

- Input/Output:
  - `Input`, `Output`
- Dense/core:
  - `Dense`, `Activation`
- Convolutional:
  - `Conv2D`, `Conv1D`, `Conv2DTranspose`, `SeparableConv2D`, `ZeroPadding2D`, `Cropping2D`
- Pooling:
  - `MaxPool2D`, `AveragePooling2D`, `GlobalAveragePooling2D`
- Sequence:
  - `Embedding`, `LSTM`, `GRU`, `Bidirectional`, `TimeDistributed`
- Transform/merge:
  - `Flatten`, `Reshape`, `Permute`, `Merge`
- Regularization:
  - `Dropout`, `BatchNormalization`, `LayerNormalization`, `GaussianNoise`, `SpatialDropout2D`

Parameter helper layer:

- `layers/parameters.ts` derives form specs and default params from definitions.
- Adds synthetic `multiplier` field where supported.
- Supports conditional parameter rendering.

Display helper layer:

- `layer-display.ts` computes compact display tokens shown on each node.

### 3.9 Palette and templates

`BlockPalette` has two tabs:

- Layers: grouped by categories from `categories.ts`
- Templates: prebuilt networks from `templates/index.ts`

Current template IDs:

- `simple-classifier`
- `image-classifier-lenet`
- `text-classifier-lstm`
- `tabular-mlp`
- `dense-autoencoder`
- `resnet-mini`

Templates include full serialized React Flow-like node/edge structures plus metadata.

### 3.10 Code generation details (`code-generation.ts`)

Keras generation:

- `generateKerasCode(layers)`:
  - Sequential API path
  - auto import set based on used layers
- `generateFunctionalKerasCode(dagResult)`:
  - for multi-input/multi-output/branching/merge graphs
  - creates `Model(inputs=..., outputs=...)`

PyTorch generation (`generatePyTorchCode`):

- Emits `nn.Module` class with generated `self.layerN` modules.
- Attempts shape tracking to fill `in_features` and `in_channels`.
- Handles some special flow in `forward()`:
  - `Flatten`
  - RNN output unpacking
  - `GlobalAveragePooling2D` flattening
  - `Merge` modes with residual-style assumptions

Agent caveats in PyTorch path:

- Marked beta in UI.
- Merge handling assumes residual tensors (`residual`) and may not generalize to arbitrary DAG multi-parents.
- Layer coverage is not equal to Keras path for all cases.

### 3.11 Import/export project format

Project export JSON contains:

- `nodes`
- `edges`
- `metadata`:
  - `exportedAt`
  - `version`

Import expects `nodes` and `edges` keys and loads directly into store.

### 3.12 Keyboard shortcuts and interaction model

- Undo: `Ctrl/Cmd + Z`
- Redo: `Ctrl/Cmd + Shift + Z` or `Ctrl/Cmd + Y`
- Copy selected nodes: `Ctrl/Cmd + C`
- Paste copied nodes: `Ctrl/Cmd + V`
- Select all nodes: `Ctrl/Cmd + A`
- Node delete by key is intentionally blocked in canvas.

### 3.13 High-value extension playbook (for agents)

To add a new layer end-to-end:

1. Add layer entry in `layer-definitions.ts`:
   - metadata
   - params
   - `validateInputs`
   - `computeShape`
   - `generateCode.keras` (+ optionally pytorch)
2. Ensure category mapping in:
   - `categories.ts` (`layerCategoryMap`)
3. Verify parameter rendering in node popover:
   - no extra code usually needed; form is definition-driven
4. Validate code generation paths:
   - Sequential Keras
   - Functional Keras for DAG cases
   - PyTorch if supported
5. Manually test:
   - shape errors on invalid inputs
   - node display tokens
   - import/export roundtrip

To add a new template:

1. Add template object in `lib/templates/index.ts` with unique `id`.
2. Ensure `category` matches `templateCategories`.
3. Use node `data.type` values that exactly match known layer types.

### 3.14 Known issues and inconsistencies (important)

1. License inconsistency:
   - `package.json` says `AGPL-3.0-only`.
   - README mentions MPL-2.0 and references `LICENSE.md`.
2. Duplicate/legacy store:
   - `flow-store-new.ts` exists but app imports `flow-store.ts`.
3. Category mismatch risk:
   - `Merge` coloring map (`layerCategoryMap`) assigns `"transformation"`, while layer metadata category is `"merge"`.
4. Debug logs left in UI paths:
   - `BlockPalette`, `CopyPasteControls`, `DeletableEdge`.
5. Desktop-first layout:
   - `AppShell` hard min width `1280`, weak mobile behavior.

---

## 4) Project B: `teachablemachine-community/libraries/image` Deep Dive

### 4.1 What it is
This is the Teachable Machine image helper library (`@teachablemachine/image`) for TFJS-based browser usage:

- Load exported Teachable Machine image models (`model.json` + `metadata.json`)
- Predict classes from image/canvas/video
- Webcam helper utility
- Optional transfer-learning training helper (`TeachableMobileNet`)

### 4.2 Stack and toolchain profile

- TypeScript (legacy TS ~3.6 style)
- TFJS peer dependency pinned to `1.3.1`
- Build:
  - `tsc` + webpack 4 UMD bundle
- Test:
  - Karma + Mocha + Chai + Puppeteer
- Lint:
  - TSLint

This is older tooling and API-era code.

### 4.3 Key files

- Public exports:
  - `src/index.ts`
- Core inference/loading:
  - `src/custom-mobilenet.ts`
- Transfer-learning trainer:
  - `src/teachable-mobilenet.ts`
- Utilities:
  - `src/utils/tf.ts`
  - `src/utils/canvas.ts`
  - `src/utils/webcam.ts`
- Build/version:
  - `webpack.config.js`
  - `karma.conf.js`
  - `scripts/make-version.js`
  - `scripts/increment-version.js`
- Tests:
  - `test/image.test.ts`
  - `test/image.test.html`
  - `test/snippet.test.html`

### 4.4 Public API surface (`src/index.ts`)

Exports include:

- Types/constants:
  - `Metadata`
  - `IMAGE_SIZE` (224)
  - `ClassifierInputSource`
- Inference model:
  - `CustomMobileNet`
  - `load(modelUrl, metadata?)`
  - `loadFromFiles(modelFile, weightsFile, metadataFile)`
  - `loadTruncatedMobileNet(modelOptions?)`
- Training model:
  - `TeachableMobileNet`
  - `createTeachable(metadata, modelOptions?)`
- Webcam helper:
  - `Webcam`
- Version:
  - `version`

### 4.5 Inference path (`custom-mobilenet.ts`)

`CustomMobileNet` capabilities:

- `getTotalClasses()`
- `getClassLabels()`
- `predict(image, flipped?)`:
  - returns probabilities for all classes in label order
- `predictTopK(image, maxPredictions?, flipped?)`:
  - returns top-K sorted by score

Preprocessing path:

1. `cropTo(...)` from `utils/canvas.ts` center-crops and scales to expected size.
2. `capture(...)` from `utils/tf.ts`:
   - `tf.browser.fromPixels`
   - optional grayscale conversion
   - expand batch dimension
   - normalize to range near `[-1, 1]`

Loading:

- `load(modelUrl, metadata?)` loads TFJS layers model and metadata.
- `loadFromFiles(...)` loads browser file objects for model/weights/metadata.

### 4.6 Training path (`teachable-mobilenet.ts`)

`TeachableMobileNet` extends `CustomMobileNet` and adds transfer learning:

- Stores per-class activations in memory:
  - `examples: Float32Array[][]`
- `addExample(classIndex, sample)`:
  - runs sample through truncated MobileNet backbone
  - stores resulting activation vector
- `prepare()`:
  - builds train/validation tf.data datasets
- `train(params, callbacks?)`:
  - builds 2-layer dense classification head
  - compiles with Adam + categorical crossentropy
  - fits dataset
  - combines truncated backbone + trained head into final `this.model`
- `predict`/`predictTopK` post-training
- metadata helpers:
  - `setLabels`, `setLabel`, `getLabels`, `setName`, `getName`
- control helpers:
  - `stopTraining()`
  - `setSeed(seedString)`
- analysis helper:
  - `calculateAccuracyPerClass()`

Training defaults/behavior:

- Validation fraction is hardcoded (`0.15`).
- Head architecture:
  - Dense(`denseUnits`, relu)
  - Dense(`numClasses`, softmax)

### 4.7 MobileNet options and checkpoints

`ModelOptions` supports:

- `version` (1 or 2)
- `alpha`
- `checkpointUrl`
- `trainingLayer`

Behavior:

- If custom `checkpointUrl` + `trainingLayer` are provided, built-in `version/alpha` URLs are ignored.
- Defaults:
  - V1: alpha default `0.25`, training layer `conv_pw_13_relu`
  - V2: alpha default `0.35`, training layer `out_relu`

`loadTruncatedMobileNet`:

- V1 path appends `Flatten`.
- V2 path appends `GlobalAveragePooling2D`.

### 4.8 Webcam helper (`utils/webcam.ts`)

`Webcam` class offers:

- constructor `(width, height, flip)`
- `setup(options?)`
- `play()`, `pause()`, `stop()`
- `update()` -> draws latest frame to `canvas`

Behavior details:

- Uses `navigator.mediaDevices.getUserMedia`.
- Hardcodes `options.width = 640` before requesting stream.
- `update()` calls `renderCameraToCanvas()` and center-crops to square.
- flip support uses canvas flipping in crop utility.

### 4.9 Build/test commands and constraints

From `libraries/image/package.json`:

- Build:
  - `npm run build`
  - `npm run build-clean`
- Test:
  - `npm test`
  - `npm run test-watch`
- Dev:
  - `npm run dev` (bundle watch + karma watch)

Test suite notes:

- `test/image.test.ts` is heavy and network-dependent (downloads datasets from Google Cloud).
- Headless Chrome no-sandbox launcher is configured in `karma.conf.js`.

### 4.10 High-value extension playbook (for agents)

For inference-only updates:

1. Work in `custom-mobilenet.ts` + `utils/*`.
2. Keep `load`/`predict` API shape stable.
3. Validate in both TS tests and browser snippet HTML.

For training behavior changes:

1. Edit `teachable-mobilenet.ts`.
2. Recheck:
   - dataset split
   - training callbacks
   - memory disposal
3. Run CI-style tests where possible (network required).

For modernizing toolchain (separate project recommended):

1. Unpin TFJS version after compatibility testing.
2. Replace TSLint and webpack 4 incrementally.
3. Keep UMD/global API compatibility if browser snippet consumers exist.

### 4.11 Known issues and risks (important)

1. Version mismatch risk in source:
   - `package.json` is `0.8.5-alpha2`
   - `src/version.ts` currently shows `0.8.4-alpha2`
   - `make-version` must be run to sync.
2. `increment-version.js` appears broken:
   - references undefined variables (`midPeriod`) in minor path.
3. `prepare()` validation bug in trainer:
   - loops `for (const classes in this.examples)` and checks `classes.length`, which checks string index length, not sample count.
4. `CustomMobileNet.dispose()` assumes `this.truncatedModel` exists:
   - instances created by `load()` do not clearly initialize truncated backbone; dispose safety should be reviewed.
5. Legacy dependency surface:
   - peer TFJS pinned to `1.3.1`; compatibility with modern TFJS is not guaranteed.

---

## 5) Relationship Between Both Projects

These projects solve different layers of ML workflow:

- BlockDL:
  - visual architecture design
  - Python code export for model authoring
- TM Image library:
  - browser inference/training for Teachable Machine-exported models

They are not directly wired together in this workspace.

Potential integration direction if needed:

- Use BlockDL-generated architecture code for Python training pipelines.
- Export trained model to TFJS format and consume with TM-style inference flows, but this requires separate conversion and metadata conventions.

---

## 6) Practical Agent Checklist

When picking up work in `blockdl`:

1. Start at `src/App.tsx` and `src/lib/flow-store.ts`.
2. Confirm whether change touches:
   - graph validation (`dag-parser` / `shape-computation`)
   - layer definitions (`layer-definitions`)
   - code generation (`code-generation`)
3. If adding layer features, update category + display + generator paths.
4. Manual test undo/redo, copy/paste, and import/export after graph mutations.

When picking up work in `libraries/image`:

1. Decide whether task is inference-only (`custom-mobilenet`) or training (`teachable-mobilenet`).
2. Preserve public API exported from `src/index.ts`.
3. Check version synchronization (`scripts/make-version.js`) before release-style build.
4. Treat tests as network/browser dependent and expensive.

---

## 7) Useful Commands

From `blockdl/`:

```bash
npm install
npm run dev
npm run build
npm run lint
```

From `teachablemachine-community/libraries/image/`:

```bash
npm install
npm run build-clean
npm test
```

---

## 8) Final Notes for Future Agents

- Prefer minimal, definition-driven edits in BlockDL (most behavior derives from `layer-definitions.ts`).
- In TM image library, assume legacy constraints first; modernization is possible but should be an explicit, isolated effort.
- Keep an eye on local git state in nested repos before committing or packaging.
