# Plan: Definition-Driven Teachable Machine Image Clone

> **Project**: `guategeeks-teachable-machine`
> **Goal**: Clone `@teachablemachine/image` functionality into this Vite+React+TypeScript project, restructured using BlockDL's definition-driven architecture pattern.
> **Date**: 2026-03-01

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Architecture Overview](#3-architecture-overview)
4. [Definition-Driven Pattern (from BlockDL)](#4-definition-driven-pattern-from-blockdl)
5. [Target File Structure](#5-target-file-structure)
6. [Phase 0: TFJS Compatibility Spike](#6-phase-0-tfjs-compatibility-spike)
7. [Phase 1: Foundation — Types & Definitions](#7-phase-1-foundation--types--definitions)
8. [Phase 2: Preprocessing & IO](#8-phase-2-preprocessing--io)
9. [Phase 3: Engine — Load & Predict](#9-phase-3-engine--load--predict)
10. [Phase 4: Engine — Train](#10-phase-4-engine--train)
11. [Phase 5: Facade & Backward Compatibility](#11-phase-5-facade--backward-compatibility)
12. [Phase 6: Webcam & UI Components](#12-phase-6-webcam--ui-components)
13. [Phase 7: State Management](#13-phase-7-state-management)
14. [Dependencies to Install](#14-dependencies-to-install)
15. [Risks & Mitigations](#15-risks--mitigations)
16. [Known Bugs in Original to Fix](#16-known-bugs-in-original-to-fix)
17. [Definition Schema Reference](#17-definition-schema-reference)
18. [Testing Strategy](#18-testing-strategy)
19. [Decision Log](#19-decision-log)

---

## 1. Executive Summary

We clone the Teachable Machine Image library's **6 core operations** (load backbone, preprocess image, infer, collect samples, train head, manage data) into a modern architecture inspired by BlockDL's single-source-of-truth definition pattern.

**Instead of** a monolithic class hierarchy (`CustomMobileNet → TeachableMobileNet`), we use:

```
┌─────────────────────────────────────────────┐
│  Facade (backward-compatible public API)     │  ← What users import
├─────────────────────────────────────────────┤
│  Runtime Engine (executes pipeline steps)    │  ← Reads definitions, runs TFJS ops
├─────────────────────────────────────────────┤
│  Definitions (declarative pipeline configs)  │  ← Single source of truth
└─────────────────────────────────────────────┘
```

**Key principle**: Adding a new model type or changing behavior = editing definitions, not subclassing.

---

## 2. Problem Statement

### What exists today

The original `@teachablemachine/image` library (`teachablemachine-community/libraries/image/src/`):

| File                     | Responsibility                                        | Lines |
| ------------------------ | ----------------------------------------------------- | ----- |
| `custom-mobilenet.ts`    | Model loading + inference (`CustomMobileNet` class)   | 322   |
| `teachable-mobilenet.ts` | Transfer learning trainer (extends `CustomMobileNet`) | 486   |
| `utils/canvas.ts`        | Image cropping/resizing                               | 72    |
| `utils/tf.ts`            | Tensor capture + normalization                        | 65    |
| `utils/webcam.ts`        | Webcam helper (uses `autobind-decorator`)             | 130   |
| `version.ts`             | Auto-generated version constant                       | 6     |
| `index.ts`               | Public API exports                                    | 30    |

### What's wrong with it

1. **Frozen on legacy tooling**: TypeScript ~3.6, Webpack 4, Karma, TSLint, `autobind-decorator`
2. **TFJS pinned to 1.3.1**: Modern TFJS is 4.x+
3. **Monolithic class hierarchy**: Adding new model types requires subclassing
4. **Mixed concerns**: Model config (what) is tangled with execution (how) inside classes
5. **Known bugs**: `prepare()` validation bug, `dispose()` safety issue, version mismatch (see §16)

### What we want

- Same public API shape (backward-compatible imports)
- Modern toolchain (Vite 7, TS 5.9 strict, ESLint, Vitest)
- Definition-driven architecture (BlockDL pattern)
- Extensible via definitions, not inheritance
- Fixed known bugs from original

---

## 3. Architecture Overview

### Original TM Image: 6 Core Operations

| #   | Operation        | Original Location                   | Input                                  | Output                                 |
| --- | ---------------- | ----------------------------------- | -------------------------------------- | -------------------------------------- |
| 1   | Load backbone    | `loadTruncatedMobileNet()`          | ModelOptions (version, alpha, URL)     | Truncated `tf.LayersModel`             |
| 2   | Preprocess image | `cropTo()` + `capture()`            | HTMLImage/Video/Canvas + metadata      | Tensor4D `[1, 224, 224, 3]`            |
| 3   | Infer (predict)  | `CustomMobileNet.predict()`         | Preprocessed tensor + model            | Class probabilities                    |
| 4   | Collect samples  | `TeachableMobileNet.addExample()`   | Image + class index + truncated model  | `Float32Array` activations             |
| 5   | Train head       | `TeachableMobileNet.train()`        | Collected samples + TrainingParameters | Joint model (backbone + head)          |
| 6   | Manage data      | `prepare()`, `convertToTfDataset()` | Raw samples array                      | `tf.data.Dataset` (train + validation) |

### New Architecture: Definition → Engine → Facade

```
definitions/                     engine/                        facade/
┌──────────────────┐            ┌──────────────────┐           ┌──────────────────┐
│ backbone-defs.ts │───reads───▶│ backbone-loader  │◀──wraps──│ CustomMobileNet   │
│ (v1, v2 configs) │            │                  │           │ (compat class)    │
├──────────────────┤            ├──────────────────┤           ├──────────────────┤
│ training-defs.ts │───reads───▶│ trainer.ts       │◀──wraps──│ TeachableMobileNet│
│ (epochs, lr, etc)│            │ head-builder.ts  │           │ (compat class)    │
├──────────────────┤            ├──────────────────┤           ├──────────────────┤
│ preprocess-defs  │───reads───▶│ predictor.ts     │           │ load()            │
│ (size, norm, etc)│            │                  │           │ createTeachable() │
└──────────────────┘            └──────────────────┘           └──────────────────┘
```

---

## 4. Definition-Driven Pattern (from BlockDL)

### How BlockDL does it

BlockDL's `layer-definitions.ts` is the single source of truth. Each layer definition contains:

```typescript
// BlockDL pattern (for reference)
interface LayerDefinition {
  metadata: { category; icon; description; tags; performance };
  parameters: ParameterDefinition[]; // drives form UI automatically
  validateInputs: (shapes, params) => { isValid; errorMessage };
  computeShape: (shapes, params) => number[];
  generateCode: { keras: (params) => string; pytorch?: (params) => string };
}
```

This drives:

- **UI**: Form fields auto-generated from `parameters` (no per-layer component code)
- **Validation**: Parameter validation from `parameters[].validation`
- **Shape computation**: `computeShape` called by the engine
- **Code generation**: `generateCode` called by the code viewer

### How we adapt it for ML pipelines

Our domain is different: we **execute** instead of generating code. But the definition pattern maps perfectly:

| BlockDL Concept                | Our Analog                                 | Mapping                        |
| ------------------------------ | ------------------------------------------ | ------------------------------ |
| `layerDefinitions` record      | `backboneDefinitions` record               | ✅ Same pattern                |
| `parameters[]` with validation | Model options + training params            | ✅ Same pattern                |
| `computeShape()`               | Shape propagation through pipeline         | ✅ Simpler (linear, not DAG)   |
| `generateCode()`               | Not needed (we execute directly)           | ❌ Replace with runtime engine |
| `validateInputs()`             | Input validation (image dims, class count) | ✅ Same pattern                |
| `categories.ts`                | Pipeline stage grouping                    | ⚠️ Optional, nice-to-have      |
| `flow-store.ts` (zustand)      | `pipeline-store.ts` (pipeline state)       | ✅ Same pattern, simpler       |

### Shared `ParameterDefinition` interface

We reuse BlockDL's `ParameterDefinition` type exactly:

```typescript
interface ParameterDefinition {
  key: string;
  type: "number" | "text" | "select" | "boolean";
  label: string;
  description?: string;
  default?: string | number | boolean;
  validation?: {
    min?: number;
    max?: number;
    required?: boolean;
    pattern?: string;
  };
  options?: { value: string; label: string; description?: string }[];
  conditional?: { showWhen?: Record<string, string | string[]> };
}
```

This means any UI form component that works with BlockDL parameter definitions also works with our definitions.

---

## 5. Target File Structure

```
src/
├── features/
│   └── teachable-image/                  # Main feature module
│       ├── index.ts                      # Feature barrel export
│       │
│       ├── types/                        # TypeScript type definitions
│       │   ├── definitions.ts            #   ParameterDefinition, BackboneDefinition, etc.
│       │   ├── metadata.ts              #   Metadata interface (from original)
│       │   ├── pipeline.ts              #   Pipeline state types
│       │   └── predictions.ts           #   Prediction result types
│       │
│       ├── definitions/                  # ← SINGLE SOURCE OF TRUTH
│       │   ├── backbone-definitions.ts   #   MobileNet v1 & v2 configs
│       │   ├── training-definitions.ts   #   Training parameter definitions
│       │   └── preprocessing-definitions.ts  # Input size, normalization constants
│       │
│       ├── engine/                       # Runtime engine (reads definitions)
│       │   ├── backbone-loader.ts        #   Loads & truncates backbone from definition
│       │   ├── head-builder.ts           #   Builds classifier head from definition
│       │   ├── predictor.ts             #   predict() and predictTopK()
│       │   └── trainer.ts               #   Training loop with callbacks
│       │
│       ├── preprocessing/               # Pure image preprocessing functions
│       │   ├── crop.ts                  #   Center crop & resize (from canvas.ts)
│       │   ├── capture.ts              #   Tensor capture & normalize (from tf.ts)
│       │   └── grayscale.ts            #   Grayscale conversion
│       │
│       ├── data/                         # Sample collection & dataset management
│       │   ├── sample-store.ts          #   Per-class activation storage
│       │   ├── dataset-builder.ts       #   Converts samples → tf.data.Dataset
│       │   └── shuffle.ts              #   Fisher-Yates with optional seed
│       │
│       ├── io/                          # Model I/O
│       │   ├── model-loader.ts          #   Load model from URL or files
│       │   ├── model-saver.ts           #   Save model + metadata
│       │   └── metadata.ts             #   Parse/fill metadata JSON
│       │
│       ├── input/                       # Input sources
│       │   └── webcam.ts               #   Webcam helper (no autobind)
│       │
│       ├── facade/                      # Backward-compatible API
│       │   ├── custom-mobilenet.ts      #   CustomMobileNet wrapper
│       │   ├── teachable-mobilenet.ts   #   TeachableMobileNet wrapper
│       │   └── index.ts               #   Public API (matches original exports)
│       │
│       ├── stores/                      # State management (zustand)
│       │   └── pipeline-store.ts       #   Current pipeline state
│       │
│       └── components/                  # React UI components
│           ├── TrainingPanel.tsx        #   Auto-generated from training definitions
│           ├── PredictionView.tsx       #   Display prediction results
│           └── WebcamCapture.tsx        #   Webcam preview + capture
│
├── lib/                                 # Pre-configured external libraries
│   └── tfjs.ts                         #   TFJS import + backend setup
│
├── App.tsx                             # Application shell
├── main.tsx                            # Entry point
└── index.css                           # Global styles
```

### File mapping: Original → New

| Original File                            | New Location                                                                                                | Notes                                          |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| `custom-mobilenet.ts` (class)            | Split into `engine/backbone-loader.ts`, `engine/predictor.ts`, `io/model-loader.ts`, `io/metadata.ts`       | Decomposed by responsibility                   |
| `custom-mobilenet.ts` (config/constants) | `definitions/backbone-definitions.ts`                                                                       | Extracted to definitions                       |
| `teachable-mobilenet.ts` (class)         | Split into `engine/trainer.ts`, `engine/head-builder.ts`, `data/sample-store.ts`, `data/dataset-builder.ts` | Decomposed by responsibility                   |
| `utils/canvas.ts`                        | `preprocessing/crop.ts`                                                                                     | Pure functions, same logic                     |
| `utils/tf.ts`                            | `preprocessing/capture.ts`, `preprocessing/grayscale.ts`                                                    | Split grayscale out                            |
| `utils/webcam.ts`                        | `input/webcam.ts`                                                                                           | Drop `autobind-decorator`, use arrow functions |
| `version.ts`                             | Removed (use `package.json` version)                                                                        | No auto-generation needed                      |
| `index.ts`                               | `facade/index.ts` + `index.ts` (feature barrel)                                                             | Facade for compat + clean feature export       |

---

## 6. Phase 0: TFJS Compatibility Spike

> **Gate**: Must pass before committing to the architecture.
> **Effort**: ~1 day

### Why this is first

The original library pins TFJS to `1.3.1`. We need TFJS 4.x+. The MobileNet model checkpoint URLs hosted on Google Storage (`storage.googleapis.com/tfjs-models/...`) may not be compatible. If they aren't, the entire plan changes.

### Tasks

1. **Install TFJS**

   ```bash
   npm install @tensorflow/tfjs@latest
   ```

2. **Create spike test**: `src/spike/tfjs-compat.test.ts`
   - Test: Load MobileNet v1 (alpha 0.25) from Google Storage URL
   - Test: Load MobileNet v2 (alpha 0.35) from Google Storage URL
   - Test: `getLayer('conv_pw_13_relu')` works on v1
   - Test: `getLayer('out_relu')` works on v2
   - Test: Truncated model predicts on a dummy `[1, 224, 224, 3]` tensor
   - Test: `tf.layers.flatten()` and `tf.layers.globalAveragePooling2d()` work as sequential add-ons

3. **Configure Vitest** (first time setup)

   ```bash
   npm install -D vitest @vitest/coverage-v8
   ```

4. **Document results** in `docs/spike-tfjs-results.md`

### Pass/Fail Criteria

| Criterion                            | Pass | Fail Action                                         |
| ------------------------------------ | ---- | --------------------------------------------------- |
| Both model URLs load                 | ✅   | Pin TFJS to known-compatible version                |
| `getLayer()` returns expected layers | ✅   | Investigate layer name changes across TFJS versions |
| Prediction runs without error        | ✅   | Debug tensor shape mismatches                       |
| All tests pass in under 30s          | ✅   | Accept longer test times for integration tests      |

### Deliverables

- [ ] `vitest.config.ts` created
- [ ] `src/spike/tfjs-compat.test.ts` created and passing
- [ ] `docs/spike-tfjs-results.md` documenting compatibility findings
- [ ] Decision: which TFJS version to use

---

## 7. Phase 1: Foundation — Types & Definitions

> **Effort**: 1-2 days
> **Depends on**: Phase 0 (TFJS version decision)

### Tasks

#### 7.1 Create type definitions

**File: `src/features/teachable-image/types/definitions.ts`**

```typescript
// Reuse BlockDL's ParameterDefinition shape exactly
export interface ParameterDefinition {
  key: string;
  type: "number" | "text" | "select" | "boolean";
  label: string;
  description?: string;
  default?: string | number | boolean;
  validation?: {
    min?: number;
    max?: number;
    required?: boolean;
    pattern?: string;
  };
  options?: SelectOption[];
  conditional?: {
    showWhen?: Record<string, string | string[]>;
  };
}

export interface SelectOption {
  value: string;
  label: string;
  description?: string;
}

export interface BackboneDefinition {
  id: string;
  metadata: {
    name: string;
    description: string;
    icon: string;
    version: number;
  };
  parameters: ParameterDefinition[];
  resolveCheckpointUrl: (params: Record<string, unknown>) => string;
  trainingLayerName: string;
  postTruncation: "flatten" | "globalAveragePooling2d";
  inputSize: number;
  defaultAlpha: number;
}

export interface TrainingDefinition {
  parameters: ParameterDefinition[];
  validationFraction: number;
  headArchitecture: "two_layer_dense"; // extensible later
}

export interface PreprocessingDefinition {
  inputSize: number;
  normalization: { divisor: number; offset: number }; // (pixel / 127) - 1
  supportGrayscale: boolean;
}
```

**File: `src/features/teachable-image/types/metadata.ts`**

```typescript
// Direct port from original, with strict types
export interface Metadata {
  tfjsVersion: string;
  tmVersion?: string;
  packageVersion: string;
  packageName: string;
  modelName?: string;
  timeStamp?: string;
  labels: string[];
  userMetadata?: Record<string, unknown>;
  grayscale?: boolean;
  imageSize?: number;
}
```

**File: `src/features/teachable-image/types/predictions.ts`**

```typescript
export interface Prediction {
  className: string;
  probability: number;
}

export type ClassifierInputSource =
  | HTMLImageElement
  | HTMLCanvasElement
  | HTMLVideoElement
  | ImageBitmap;
```

#### 7.2 Create backbone definitions

**File: `src/features/teachable-image/definitions/backbone-definitions.ts`**

Two entries: `mobilenet_v1` and `mobilenet_v2`, each with:

- `metadata` (name, description, icon, version number)
- `parameters` (alpha select with valid options per version)
- `resolveCheckpointUrl()` function
- `trainingLayerName` string
- `postTruncation` enum value
- `inputSize` (224)

#### 7.3 Create training definitions

**File: `src/features/teachable-image/definitions/training-definitions.ts`**

Parameter definitions for: `epochs`, `batchSize`, `learningRate`, `denseUnits`

- Include `validation` (min/max) for each
- Include sensible `default` values matching original

#### 7.4 Create preprocessing definitions

**File: `src/features/teachable-image/definitions/preprocessing-definitions.ts`**

Constants: `IMAGE_SIZE = 224`, normalization config `{ divisor: 127, offset: 1 }`

### Tests (write first)

**File: `src/features/teachable-image/definitions/__tests__/backbone-definitions.test.ts`**

- Test: both `mobilenet_v1` and `mobilenet_v2` exist in definitions record
- Test: v1 resolves correct URL for each valid alpha (0.25, 0.50, 0.75, 1.0)
- Test: v2 resolves correct URL for each valid alpha (0.35, 0.50, 0.75, 1.0)
- Test: v1 uses `conv_pw_13_relu` as training layer
- Test: v2 uses `out_relu` as training layer
- Test: v1 uses `flatten` post-truncation
- Test: v2 uses `globalAveragePooling2d` post-truncation
- Test: all parameters have valid defaults
- Test: all parameter options have non-empty values and labels

**File: `src/features/teachable-image/definitions/__tests__/training-definitions.test.ts`**

- Test: all 4 training parameters exist (epochs, batchSize, learningRate, denseUnits)
- Test: all have sensible defaults
- Test: validation ranges are reasonable (e.g., epochs min 1)

### Deliverables

- [ ] `types/definitions.ts` — all definition interfaces
- [ ] `types/metadata.ts` — Metadata interface
- [ ] `types/predictions.ts` — Prediction types
- [ ] `definitions/backbone-definitions.ts` — v1 & v2 configs
- [ ] `definitions/training-definitions.ts` — training params
- [ ] `definitions/preprocessing-definitions.ts` — constants
- [ ] All definition tests passing

---

## 8. Phase 2: Preprocessing & IO

> **Effort**: 1-2 days
> **Depends on**: Phase 1

### Tasks

#### 8.1 Port image preprocessing

**File: `src/features/teachable-image/preprocessing/crop.ts`**

Port from `utils/canvas.ts`:

- `cropTo(image, size, flipped?, canvas?)` — center crop + scale to square
- `resize(image, scale, canvas?)` — scale helper
- Remove `resizeMinTo` and `resizeMaxTo` if unused
- Fix: proper null check on `canvas.getContext('2d')` (original uses `!`)

**File: `src/features/teachable-image/preprocessing/capture.ts`**

Port from `utils/tf.ts`:

- `capture(rasterElement, grayscale?)` — `fromPixels` → crop → expand → normalize
- `cropTensor(img, grayscaleModel?, grayscaleInput?)` — tensor center crop

**File: `src/features/teachable-image/preprocessing/grayscale.ts`**

Extract grayscale logic from `cropTensor` into its own pure function.

#### 8.2 Port metadata handling

**File: `src/features/teachable-image/io/metadata.ts`**

Port from `custom-mobilenet.ts`:

- `fillMetadata(data)` — fill optional fields with defaults
- `isMetadata(c)` — type guard
- `processMetadata(metadata)` — fetch URL or validate object

### Tests (write first)

**File: `src/features/teachable-image/preprocessing/__tests__/crop.test.ts`**

- Test: `cropTo` returns canvas of correct dimensions
- Test: `cropTo` with flip produces flipped output
- Test: `cropTo` with video element uses videoWidth/videoHeight
- Test: `resize` scales correctly

**File: `src/features/teachable-image/preprocessing/__tests__/capture.test.ts`**

- Test: `capture` returns tensor of shape `[1, H, W, 3]`
- Test: `capture` normalizes to range `[-1, 1]`
- Test: `capture` with grayscale produces shape `[1, H, W, 1]`
- Test: no tensor leaks (check `tf.memory().numTensors` before/after)

**File: `src/features/teachable-image/io/__tests__/metadata.test.ts`**

- Test: `fillMetadata` provides defaults for missing fields
- Test: `fillMetadata` preserves provided fields
- Test: `isMetadata` returns true for valid metadata
- Test: `isMetadata` returns false for non-metadata objects
- Test: `processMetadata` handles string URL (mock fetch)
- Test: `processMetadata` handles Metadata object directly

### Deliverables

- [ ] `preprocessing/crop.ts`
- [ ] `preprocessing/capture.ts`
- [ ] `preprocessing/grayscale.ts`
- [ ] `io/metadata.ts`
- [ ] All preprocessing and IO tests passing

---

## 9. Phase 3: Engine — Load & Predict

> **Effort**: 2-3 days
> **Depends on**: Phase 1, Phase 2

### Tasks

#### 9.1 Backbone loader (definition-driven)

**File: `src/features/teachable-image/engine/backbone-loader.ts`**

```typescript
// Pseudocode — reads definition, executes TFJS ops
export async function loadBackbone(
  definition: BackboneDefinition,
  params: Record<string, unknown>,
): Promise<tf.Sequential> {
  const url = definition.resolveCheckpointUrl(params);
  const mobilenet = await tf.loadLayersModel(url);
  const layer = mobilenet.getLayer(definition.trainingLayerName);
  const truncated = tf.model({
    inputs: mobilenet.inputs,
    outputs: layer.output,
  });

  const model = tf.sequential();
  model.add(truncated);

  if (definition.postTruncation === "flatten") {
    model.add(tf.layers.flatten());
  } else {
    model.add(tf.layers.globalAveragePooling2d({}));
  }

  return model;
}
```

Key difference from original: the function doesn't contain model-specific config — it reads it from the definition.

#### 9.2 Predictor

**File: `src/features/teachable-image/engine/predictor.ts`**

```typescript
export async function predict(
  model: tf.LayersModel,
  image: ClassifierInputSource,
  metadata: Metadata,
  flipped?: boolean,
): Promise<Prediction[]>;

export async function predictTopK(
  model: tf.LayersModel,
  image: ClassifierInputSource,
  metadata: Metadata,
  maxPredictions?: number,
  flipped?: boolean,
): Promise<Prediction[]>;
```

Pure functions, no class needed. They:

1. Call `cropTo()` from preprocessing
2. Call `capture()` from preprocessing
3. Run `model.predict()`
4. Map tensor values to `Prediction[]`
5. Dispose tensors properly

#### 9.3 Model loader

**File: `src/features/teachable-image/io/model-loader.ts`**

```typescript
export async function loadModel(
  modelUrl: string,
  metadataUrl?: string | Metadata,
): Promise<{ model: tf.LayersModel; metadata: Metadata }>;

export async function loadModelFromFiles(
  modelFile: File,
  weightsFile: File,
  metadataFile: File,
): Promise<{ model: tf.LayersModel; metadata: Metadata }>;
```

### Tests (write first)

**File: `src/features/teachable-image/engine/__tests__/backbone-loader.test.ts`**

- Test: loads backbone from v1 definition (integration, requires network)
- Test: loads backbone from v2 definition (integration, requires network)
- Test: resulting model has correct output shape for v1 (flat vector)
- Test: resulting model has correct output shape for v2 (flat vector)

**File: `src/features/teachable-image/engine/__tests__/predictor.test.ts`**

- Test: `predict` returns array with one entry per class
- Test: `predict` probabilities sum to ~1.0
- Test: `predictTopK` returns at most `maxPredictions` results
- Test: `predictTopK` results sorted by probability descending
- Test: no tensor leaks during prediction

**File: `src/features/teachable-image/io/__tests__/model-loader.test.ts`**

- Test: `loadModel` returns model + metadata
- Test: `loadModel` with metadata URL fetches and parses
- Test: `loadModel` with Metadata object uses directly
- Test: `loadModelFromFiles` loads from File objects

### Deliverables

- [ ] `engine/backbone-loader.ts`
- [ ] `engine/predictor.ts`
- [ ] `io/model-loader.ts`
- [ ] All engine/load tests passing

---

## 10. Phase 4: Engine — Train

> **Effort**: 2-3 days
> **Depends on**: Phase 3

### Tasks

#### 10.1 Data utilities

**File: `src/features/teachable-image/data/shuffle.ts`**

Port Fisher-Yates with optional `seedrandom` seed. Keep `seedrandom` dependency (small, useful).

**File: `src/features/teachable-image/data/sample-store.ts`**

```typescript
export interface SampleStore {
  examples: Float32Array[][];
  totalSamples: number;
  addExample(classIndex: number, activation: Float32Array): void;
  prepareDataset(numClasses: number): void;
  getClassSampleCount(classIndex: number): number;
}

export function createSampleStore(): SampleStore;
```

Extracted from `TeachableMobileNet`. Plain object with methods, not a class.

**File: `src/features/teachable-image/data/dataset-builder.ts`**

```typescript
export interface DatasetSplit {
  trainDataset: tf.data.Dataset<TensorContainer>;
  validationDataset: tf.data.Dataset<TensorContainer>;
}

export function buildDatasets(
  examples: Float32Array[][],
  numClasses: number,
  validationFraction: number,
  seed?: seedrandom.prng,
): DatasetSplit;
```

Port `convertToTfDataset()` as a pure function. Fix the `prepare()` validation bug (§16).

#### 10.2 Head builder (definition-driven)

**File: `src/features/teachable-image/engine/head-builder.ts`**

```typescript
export function buildClassifierHead(
  inputSize: number,
  numClasses: number,
  denseUnits: number,
  seed?: seedrandom.prng,
): tf.Sequential;
```

Builds the 2-layer Dense head from training definition parameters. Currently hardcoded in original's `train()` method.

#### 10.3 Trainer

**File: `src/features/teachable-image/engine/trainer.ts`**

```typescript
export interface TrainingResult {
  model: tf.Sequential; // joint backbone + head
  history: tf.History;
}

export async function trainModel(
  truncatedModel: tf.Sequential,
  datasets: DatasetSplit,
  params: TrainingParameters,
  numClasses: number,
  callbacks?: tf.CustomCallbackArgs,
  seed?: seedrandom.prng,
): Promise<TrainingResult>;

export function stopTraining(trainingModel: tf.LayersModel): Promise<void>;
```

Port training logic from `TeachableMobileNet.train()` as a pure function.

### Tests (write first)

**File: `src/features/teachable-image/data/__tests__/shuffle.test.ts`**

- Test: shuffle doesn't change array length
- Test: shuffle with seed produces deterministic order
- Test: shuffle without seed produces different order (probabilistic)

**File: `src/features/teachable-image/data/__tests__/sample-store.test.ts`**

- Test: `prepareDataset` creates empty arrays per class
- Test: `addExample` stores activation in correct class
- Test: `totalSamples` increments correctly
- Test: `getClassSampleCount` returns accurate count

**File: `src/features/teachable-image/data/__tests__/dataset-builder.test.ts`**

- Test: builds train and validation datasets
- Test: validation split is approximately `validationFraction`
- Test: all samples are represented exactly once across train+validation
- Test: handles edge case of 1 sample per class (all in train, none in validation)

**File: `src/features/teachable-image/engine/__tests__/head-builder.test.ts`**

- Test: builds model with correct input shape
- Test: output shape matches numClasses
- Test: 2 dense layers present (relu + softmax)

**File: `src/features/teachable-image/engine/__tests__/trainer.test.ts`**

- Test: trains and produces joint model
- Test: joint model can predict (output shape = numClasses)
- Test: callbacks are invoked (onEpochEnd)
- Test: `stopTraining` halts training early

### Deliverables

- [ ] `data/shuffle.ts`
- [ ] `data/sample-store.ts`
- [ ] `data/dataset-builder.ts`
- [ ] `engine/head-builder.ts`
- [ ] `engine/trainer.ts`
- [ ] All training tests passing

---

## 11. Phase 5: Facade & Backward Compatibility

> **Effort**: 1 day
> **Depends on**: Phase 3, Phase 4

### Why a facade?

The original API is imported like:

```typescript
import {
  load,
  CustomMobileNet,
  createTeachable,
  TeachableMobileNet,
  Webcam,
} from "@teachablemachine/image";
```

We need to support this exact import shape for users migrating from the original.

### Tasks

**File: `src/features/teachable-image/facade/custom-mobilenet.ts`**

A class that wraps the engine functions:

- Constructor stores model + metadata
- `predict()` delegates to `engine/predictor.ts`
- `predictTopK()` delegates to `engine/predictor.ts`
- `getTotalClasses()`, `getClassLabels()`, `getMetadata()` read from metadata
- `dispose()` cleans up tensors

**File: `src/features/teachable-image/facade/teachable-mobilenet.ts`**

A class that extends the facade `CustomMobileNet`:

- Internally uses `SampleStore`, `DatasetBuilder`, `HeadBuilder`, `Trainer`
- `addExample()` delegates to sample store
- `train()` delegates to trainer
- `prepare()` delegates to dataset builder
- Label management methods delegate to metadata
- `stopTraining()` delegates to trainer

**File: `src/features/teachable-image/facade/index.ts`**

Exact export shape matching original:

```typescript
export {
  CustomMobileNet,
  load,
  loadFromFiles,
  loadTruncatedMobileNet,
} from "./custom-mobilenet";
export { TeachableMobileNet, createTeachable } from "./teachable-mobilenet";
export { Webcam } from "../input/webcam";
export type { Metadata, ClassifierInputSource } from "../types/metadata";
export { IMAGE_SIZE } from "../definitions/preprocessing-definitions";
```

### Tests (write first)

**File: `src/features/teachable-image/facade/__tests__/api-compatibility.test.ts`**

- Test: `load()` returns instance with `predict` and `predictTopK` methods
- Test: `createTeachable()` returns instance with `addExample`, `train`, `predict` methods
- Test: `CustomMobileNet` has `getTotalClasses`, `getClassLabels`, `getMetadata`, `dispose`
- Test: `TeachableMobileNet` has `setLabels`, `getLabels`, `setName`, `getName`, `stopTraining`
- Test: export shape matches original (all expected symbols exported)

### Deliverables

- [ ] `facade/custom-mobilenet.ts`
- [ ] `facade/teachable-mobilenet.ts`
- [ ] `facade/index.ts`
- [ ] API compatibility tests passing

---

## 12. Phase 6: Webcam & UI Components

> **Effort**: 1-2 days
> **Depends on**: Phase 5

### Tasks

#### 12.1 Webcam helper

**File: `src/features/teachable-image/input/webcam.ts`**

Port `Webcam` class from `utils/webcam.ts`:

- **Drop** `autobind-decorator` dependency entirely
- Replace `@autobind` decorators with arrow function class properties
- Keep same public API: `setup()`, `play()`, `pause()`, `stop()`, `update()`
- Fix: proper error handling (original uses `.then(() => ..., () => reject)` pattern)

#### 12.2 React UI components (definition-driven)

**File: `src/features/teachable-image/components/TrainingPanel.tsx`**

Auto-generates form from `trainingParameterDefinitions`:

- Maps each `ParameterDefinition` to a form field
- Validates using definition `validation` rules
- Follows BlockDL's `LayerNode` popover pattern
- No hardcoded fields — purely definition-driven

**File: `src/features/teachable-image/components/PredictionView.tsx`**

Displays `Prediction[]` results:

- Bar chart or sorted list of class names + probabilities
- Highlights top prediction

**File: `src/features/teachable-image/components/WebcamCapture.tsx`**

React wrapper around `Webcam`:

- Shows live preview
- Provides capture button
- Integrates with pipeline store

### Tests

- Test: `Webcam` class has correct public API methods
- Test: `TrainingPanel` renders all definition parameters as form fields
- Test: `PredictionView` renders predictions correctly

### Deliverables

- [ ] `input/webcam.ts`
- [ ] `components/TrainingPanel.tsx`
- [ ] `components/PredictionView.tsx`
- [ ] `components/WebcamCapture.tsx`
- [ ] All webcam and component tests passing

---

## 13. Phase 7: State Management

> **Effort**: 1 day
> **Depends on**: Phase 6

### Tasks

**File: `src/features/teachable-image/stores/pipeline-store.ts`**

Zustand store managing:

```typescript
interface PipelineState {
  // Configuration (from definitions)
  selectedBackbone: string; // key into backboneDefinitions
  backboneParams: Record<string, unknown>;
  trainingParams: Record<string, unknown>;

  // Runtime state
  model: tf.LayersModel | null;
  truncatedModel: tf.Sequential | null;
  metadata: Metadata | null;
  isModelLoaded: boolean;
  isTraining: boolean;
  trainingProgress: {
    epoch: number;
    totalEpochs: number;
    accuracy: number;
  } | null;

  // Sample state
  samples: SampleStore;
  sampleCounts: number[]; // per class, for UI reactivity

  // Predictions
  lastPredictions: Prediction[] | null;

  // Actions
  loadBackbone: () => Promise<void>;
  loadModel: (url: string, metadataUrl?: string) => Promise<void>;
  addExample: (
    classIndex: number,
    image: ClassifierInputSource,
  ) => Promise<void>;
  train: () => Promise<void>;
  predict: (image: ClassifierInputSource) => Promise<Prediction[]>;
  stopTraining: () => Promise<void>;
  reset: () => void;
}
```

Pattern matches BlockDL's `flow-store.ts`:

- Debounced operations where appropriate
- Clean separation of actions and state
- No direct TFJS tensor storage in state (prevents React re-render issues)

### Tests

- Test: initial state has null model and empty samples
- Test: `loadBackbone` updates `truncatedModel` and `isModelLoaded`
- Test: `addExample` increments sample counts
- Test: `train` sets `isTraining` flag and clears it on completion
- Test: `reset` clears all state

### Deliverables

- [ ] `stores/pipeline-store.ts`
- [ ] Store tests passing

---

## 14. Dependencies to Install

### Phase 0 (Spike)

```bash
npm install @tensorflow/tfjs
npm install -D vitest @vitest/coverage-v8
```

### Phase 1-4 (Core)

```bash
npm install seedrandom
npm install -D @types/seedrandom
```

### Phase 6-7 (UI + State)

```bash
npm install zustand
```

### Dependencies intentionally NOT installed

| Original Dependency        | Reason for Removal                 |
| -------------------------- | ---------------------------------- |
| `autobind-decorator`       | Replace with arrow functions       |
| `webpack` / `webpack-cli`  | Using Vite                         |
| `karma` / `mocha` / `chai` | Using Vitest                       |
| `tslint`                   | Using ESLint                       |
| `ts-loader`                | Using Vite                         |
| `puppeteer`                | Using Vitest browser mode or jsdom |

---

## 15. Risks & Mitigations

| #   | Risk                                               | Severity  | Mitigation                                                                                                        |
| --- | -------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------- |
| 1   | **TFJS 4.x can't load Google-hosted v1/v2 models** | 🔴 High   | Phase 0 spike tests this first. Fallback: pin to TFJS 3.x or host models ourselves.                               |
| 2   | **Over-engineering for 2 model variants**          | 🟡 Medium | Follow AHA principle: concrete definitions for v1/v2, extensible record shape, no plugin system until variant 3+. |
| 3   | **Backward API compatibility constrains design**   | 🟡 Medium | Facade pattern isolates compat concerns. Internal architecture stays clean.                                       |
| 4   | **Tensor memory leaks during refactoring**         | 🟡 Medium | Write tests checking `tf.memory().numTensors` before/after operations. Strict `tf.tidy()` use.                    |
| 5   | **`seedrandom` type compatibility**                | 🟢 Low    | Has DefinitelyTyped types (`@types/seedrandom`). Test import in TS strict mode.                                   |
| 6   | **Webcam API browser differences**                 | 🟢 Low    | Original code handles this. Port as-is minus decorator.                                                           |
| 7   | **Canvas API in test environment (Node/jsdom)**    | 🟡 Medium | Use `@napi-rs/canvas` or mock Canvas for unit tests. Integration tests in browser.                                |

---

## 16. Known Bugs in Original to Fix

These bugs exist in the original `@teachablemachine/image` source. We fix them during porting.

### Bug 1: `prepare()` validation checks string length instead of sample count

**Location**: `teachable-mobilenet.ts:193-197`

```typescript
// ORIGINAL (BUGGY):
for (const classes in this.examples) {
  if (classes.length === 0) {
    // ← checks string index length ("0", "1"), not sample count
    throw new Error("Add some examples before training");
  }
}
```

**Fix in `data/dataset-builder.ts`**:

```typescript
for (let i = 0; i < examples.length; i++) {
  if (examples[i].length === 0) {
    throw new Error(
      `Class ${i} has no examples. Add some examples before training.`,
    );
  }
}
```

### Bug 2: `CustomMobileNet.dispose()` assumes `truncatedModel` exists

**Location**: `custom-mobilenet.ts:280-282`

```typescript
// ORIGINAL (UNSAFE):
public dispose() {
    this.truncatedModel.dispose(); // ← truncatedModel may be undefined when loaded via load()
}
```

**Fix in facade**: Guard with null check.

### Bug 3: Version mismatch between `package.json` and `version.ts`

**Location**: `package.json` says `0.8.5-alpha2`, `version.ts` says `0.8.4-alpha2`

**Fix**: Remove `version.ts` entirely. Use `package.json` version via Vite's `define` or import.

### Bug 4: `increment-version.js` references undefined `midPeriod` variable

**Fix**: Remove script entirely (not needed in new toolchain).

---

## 17. Definition Schema Reference

### BackboneDefinition

```typescript
{
  id: string;                    // unique key (e.g., "mobilenet_v1")
  metadata: {
    name: string;                // display name
    description: string;         // user-facing description
    icon: string;                // emoji or icon identifier
    version: number;             // MobileNet version (1 or 2)
  };
  parameters: ParameterDefinition[];  // form fields for this backbone
  resolveCheckpointUrl: (params) => string;  // generates model URL
  trainingLayerName: string;     // layer to truncate at
  postTruncation: 'flatten' | 'globalAveragePooling2d';
  inputSize: number;             // expected input image size (224)
  defaultAlpha: number;          // default width multiplier
}
```

### ParameterDefinition (shared with BlockDL)

```typescript
{
  key: string;                   // parameter key (e.g., "alpha")
  type: 'number' | 'text' | 'select' | 'boolean';
  label: string;                 // form label
  description?: string;          // tooltip/help text
  default?: string | number | boolean;
  validation?: {
    min?: number;
    max?: number;
    required?: boolean;
    pattern?: string;            // regex for text fields
  };
  options?: SelectOption[];      // for 'select' type
  conditional?: {
    showWhen?: Record<string, string | string[]>;  // conditional visibility
  };
}
```

### TrainingDefinition

```typescript
{
  parameters: ParameterDefinition[];  // epochs, batchSize, lr, denseUnits
  validationFraction: number;         // 0.15 (original hardcoded value)
  headArchitecture: 'two_layer_dense'; // currently only one option
}
```

---

## 18. Testing Strategy

### Test types per phase

| Phase            | Unit Tests                | Integration Tests          | Browser Tests         |
| ---------------- | ------------------------- | -------------------------- | --------------------- |
| 0: Spike         | —                         | ✅ TFJS model loading      | —                     |
| 1: Definitions   | ✅ Definition validity    | —                          | —                     |
| 2: Preprocessing | ✅ Pure function logic    | —                          | ⚠️ Canvas operations  |
| 3: Engine Load   | ✅ Predictor logic        | ✅ Model loading (network) | —                     |
| 4: Engine Train  | ✅ Shuffle, dataset split | ✅ Training loop           | —                     |
| 5: Facade        | ✅ API shape compliance   | ✅ End-to-end flow         | —                     |
| 6: UI            | ✅ Component rendering    | —                          | ✅ Webcam (if manual) |
| 7: State         | ✅ Store actions/state    | —                          | —                     |

### Test runner config

```typescript
// vitest.config.ts
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "jsdom", // for Canvas/DOM APIs
    globals: true,
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    coverage: {
      provider: "v8",
      include: ["src/features/teachable-image/**"],
    },
    testTimeout: 30000, // TFJS operations can be slow
  },
});
```

### Tensor leak testing pattern

```typescript
// Use this pattern in every test that touches TFJS
it("should not leak tensors", async () => {
  const before = tf.memory().numTensors;
  // ... operation under test ...
  const after = tf.memory().numTensors;
  expect(after).toBe(before);
});
```

---

## 19. Decision Log

| #   | Decision                                         | Rationale                                                              | Date       |
| --- | ------------------------------------------------ | ---------------------------------------------------------------------- | ---------- |
| 1   | Use facade pattern for backward compat           | Isolates legacy API from clean internals                               | 2026-03-01 |
| 2   | Reuse BlockDL's `ParameterDefinition` shape      | Enables shared UI components and validation logic                      | 2026-03-01 |
| 3   | Keep `seedrandom` dependency                     | Small (2KB), deterministic shuffling matters for reproducible training | 2026-03-01 |
| 4   | Drop `autobind-decorator`                        | Replaced by arrow function class properties, reduces deps              | 2026-03-01 |
| 5   | Remove `version.ts` auto-generation              | Use `package.json` version directly                                    | 2026-03-01 |
| 6   | Pure functions over class methods where possible | Better testability, tree-shakeability, composition                     | 2026-03-01 |
| 7   | Linear pipeline (not DAG)                        | TM Image is a fixed linear pipeline; DAG is overkill                   | 2026-03-01 |
| 8   | Phase 0 spike before architecture                | TFJS compat is the highest risk; verify before building                | 2026-03-01 |
| 9   | Feature-based folder structure                   | Matches project conventions and unidirectional flow                    | 2026-03-01 |
| 10  | No abstract base / plugin system                 | Only 2 model variants; follow AHA — add abstraction when needed        | 2026-03-01 |

---

## Summary Timeline

| Phase     | Name                                    | Effort         | Dependencies | Critical Path | Status  |
| --------- | --------------------------------------- | -------------- | ------------ | ------------- | ------- |
| 0         | TFJS Compatibility Spike                | 1 day          | None         | ✅ Gate       | ✅ Done |
| 1         | Types & Definitions                     | 1-2 days       | Phase 0      | ✅            | ✅ Done |
| 2         | Preprocessing & IO                      | 1-2 days       | Phase 1      | ✅            | ✅ Done |
| 3         | Engine — Load & Predict                 | 2-3 days       | Phase 1, 2   | ✅            | ✅ Done |
| 4         | Engine — Train                          | 2-3 days       | Phase 3      | ✅            | ✅ Done |
| 5         | Facade                                  | 1 day          | Phase 3, 4   | ✅            | ✅ Done |
| 6         | Webcam & UI                             | 1-2 days       | Phase 5      |               | ✅ Done |
| 7         | Training Workflow UI                    | 1 day          | Phase 6      |               | ✅ Done |
| 8         | Head Editor — Types & Layer Definitions | 1 day          | Phase 7      | ✅            |         |
| 9         | Head Editor — Engine                    | 1-2 days       | Phase 8      | ✅            |         |
| 10        | Head Editor — UI                        | 2-3 days       | Phase 9      |               |         |
| 11        | Integration & Polish                    | 1 day          | Phase 10     |               |         |
| **Total** |                                         | **15-22 days** |              |               |

**Phase 0 is a gate**: if TFJS models don't load, we stop and reassess before investing in architecture.

---

## Phase 8: Head Editor — Types & Layer Definitions

> **Effort**: 1 day
> **Depends on**: Phase 7
> **Goal**: Port a subset of BlockDL's layer definition system to enable visual editing of the classifier head architecture.

### 8.1 Context

Currently, the classifier head is hardcoded in `engine/train.ts` as a 2-layer Dense network:

```typescript
// Current hardcoded head (createClassifierHead)
tf.sequential({
  layers: [
    tf.layers.dense({
      inputShape: [inputSize],
      units: 128,
      activation: "relu",
    }),
    tf.layers.dense({ units: numClasses, activation: "softmax" }),
  ],
});
```

The goal is to let users **visually design** this head using BlockDL's layer palette and parameter editing UI. The user drags layers (Dense, Dropout, BatchNorm, Activation) into a sequence, configures parameters, and the engine builds the corresponding TFJS model.

### 8.2 Scope — Layers to Port

We port only the layer types relevant to classifier heads (not full CNN building):

| Layer                  | From BlockDL | Why                                         |
| ---------------------- | ------------ | ------------------------------------------- |
| **Dense**              | ✅           | Core building block of classifier heads     |
| **Dropout**            | ✅           | Regularization for overfitting prevention   |
| **BatchNormalization** | ✅           | Training stability                          |
| **Activation**         | ✅           | Standalone activation functions             |
| **Flatten**            | ✅           | Shape transformation (backbone may need it) |

**Not porting** (not relevant to classifier heads): Conv2D, Conv1D, Pooling layers, RNN layers, Merge layers, Input/Output, Reshape, Embedding, etc.

### 8.3 Architecture Decision: Sequential, not DAG

BlockDL supports arbitrary DAGs with merge layers. Classifier heads are **sequential** — a linear stack of layers between the backbone output and the final softmax. This simplifies the architecture significantly:

- **No `graphlib` dependency** — no need for topological sort on a linear sequence
- **No `@xyflow/react` dependency** (Phase 8) — can start with a simple list-based editor
- **Shape computation is linear** — output of layer N is input to layer N+1
- **Later (Phase 10)** — optionally add React Flow for visual DAG editing if needed

### 8.4 Types

**File: `src/features/head-editor/types.ts`**

```typescript
import type { ParameterDefinition } from "../teachable-image/types/definitions";

/** Reuses the ParameterDefinition from BlockDL / teachable-image definitions */
export type { ParameterDefinition } from "../teachable-image/types/definitions";

/** Layer category for grouping and styling */
export interface LayerCategory {
  key: string;
  label: string;
  icon: string;
  description: string;
  colors: CategoryColors;
}

export interface CategoryColors {
  bg: string; // Tailwind class, e.g. "bg-slate-50"
  border: string; // e.g. "border-slate-200"
  text: string; // e.g. "text-slate-700"
  hover: string; // e.g. "hover:border-slate-300"
}

/** A layer definition — single source of truth for each layer type */
export interface HeadLayerDefinition {
  metadata: {
    category: string; // key into categories
    icon: string; // emoji
    description: string;
    tags: string[];
  };
  parameters: ParameterDefinition[];
  validateInputs: (
    inputShape: number[],
    params: Record<string, unknown>,
  ) => { isValid: boolean; errorMessage?: string };
  computeShape: (
    inputShape: number[],
    params: Record<string, unknown>,
  ) => number[] | null;
}

/** A configured layer instance in the head sequence */
export interface HeadLayerInstance {
  id: string; // unique ID (e.g. uuid)
  type: string; // key into headLayerDefinitions
  params: Record<string, string | number | boolean>; // current parameter values
}

/** The full head configuration — output of the visual editor */
export interface HeadConfig {
  layers: HeadLayerInstance[];
}

/** Shape computation result for display */
export interface ShapeResult {
  layerId: string;
  outputShape: number[] | null;
  error?: string;
}
```

**Key differences from BlockDL's `LayerDefinition`:**

| BlockDL                                   | Head Editor                            | Reason                                            |
| ----------------------------------------- | -------------------------------------- | ------------------------------------------------- |
| `computeShape(inputShapes: number[][])`   | `computeShape(inputShape: number[])`   | Sequential = single input, not multi-input DAG    |
| `validateInputs(inputShapes: number[][])` | `validateInputs(inputShape: number[])` | Same reason                                       |
| `generateCode`                            | Not included                           | We execute directly via TFJS, not generating code |
| `supportsMultiplier`                      | Not included                           | Simplification — one layer = one instance         |

### 8.5 Layer Definitions

**File: `src/features/head-editor/definitions/head-layer-definitions.ts`**

Port 5 layers from BlockDL's `layer-definitions.ts`, adapting the interface:

```typescript
export const headLayerDefinitions: Record<string, HeadLayerDefinition> = {
  Dense: {
    /* ... */
  },
  Dropout: {
    /* ... */
  },
  BatchNormalization: {
    /* ... */
  },
  Activation: {
    /* ... */
  },
  Flatten: {
    /* ... */
  },
};
```

**Dense** parameters (from BlockDL):

- `units`: number, default 128, min 1, max 10000
- `activation`: select from relu/sigmoid/tanh/linear/softmax/swish/elu/selu
- `use_bias`: select true/false, default "true"

**Dropout** parameters:

- `rate`: number, default 0.5, min 0, max 1

**BatchNormalization** parameters:

- `axis`: number, default -1
- `momentum`: number, default 0.99, min 0, max 1
- `epsilon`: number, default 0.001, min 0

**Activation** parameters:

- `activation_function`: select from relu/sigmoid/tanh/linear/softmax/swish/elu/selu

**Flatten**: no parameters

### 8.6 Categories

**File: `src/features/head-editor/definitions/categories.ts`**

Subset of BlockDL's categories, with Tailwind color mappings:

```typescript
export const headLayerCategories: Record<string, LayerCategory> = {
  core: {
    key: "core",
    label: "Core Layers",
    icon: "🧱",
    description: "Dense, fully connected layers",
    colors: {
      bg: "bg-slate-50",
      border: "border-slate-200",
      text: "text-slate-700",
      hover: "hover:border-slate-300",
    },
  },
  regularization: {
    key: "regularization",
    label: "Regularization",
    icon: "🛡️",
    description: "Dropout, batch normalization",
    colors: {
      bg: "bg-rose-50",
      border: "border-rose-200",
      text: "text-rose-700",
      hover: "hover:border-rose-300",
    },
  },
  transformation: {
    key: "transformation",
    label: "Transformation",
    icon: "🔄",
    description: "Shape and data transformation",
    colors: {
      bg: "bg-amber-50",
      border: "border-amber-200",
      text: "text-amber-700",
      hover: "hover:border-amber-300",
    },
  },
};
```

### 8.7 Parameter Utilities

**File: `src/features/head-editor/definitions/parameters.ts`**

Port from BlockDL's `layers/parameters.ts`:

```typescript
export function getDefaultParams(
  layerType: string,
): Record<string, string | number | boolean>;
export function validateParameterValues(
  layerType: string,
  params: Record<string, unknown>,
): { isValid: boolean; errors: string[] };
export function shouldShowParameter(
  layerType: string,
  paramKey: string,
  currentParams: Record<string, unknown>,
): boolean;
```

### 8.8 Tests

**File: `src/features/head-editor/definitions/__tests__/head-layer-definitions.test.ts`**

- Test: all 5 layer types exist in the definitions record
- Test: Dense computeShape returns `[units]` for 1D input
- Test: Dense computeShape returns `[units]` for 2D input
- Test: Dropout computeShape passes through input shape unchanged
- Test: BatchNormalization computeShape passes through unchanged
- Test: Activation computeShape passes through unchanged
- Test: Flatten computeShape multiplies all dimensions
- Test: Dense validateInputs rejects 3D+ input
- Test: all layers have valid default parameters
- Test: all select parameters have non-empty options

**File: `src/features/head-editor/definitions/__tests__/parameters.test.ts`**

- Test: getDefaultParams returns correct defaults for each layer
- Test: validateParameterValues catches out-of-range values
- Test: validateParameterValues passes valid values

### 8.9 Deliverables

- [ ] `src/features/head-editor/types.ts` — all types/interfaces
- [ ] `src/features/head-editor/definitions/head-layer-definitions.ts` — 5 layer definitions
- [ ] `src/features/head-editor/definitions/categories.ts` — category colors/styling
- [ ] `src/features/head-editor/definitions/parameters.ts` — parameter utilities
- [ ] `src/features/head-editor/index.ts` — barrel export
- [ ] All definition and parameter tests passing

---

## Phase 9: Head Editor — Engine

> **Effort**: 1-2 days
> **Depends on**: Phase 8
> **Goal**: Build the runtime engine that converts a `HeadConfig` (visual editor output) into a TFJS `tf.Sequential` model.

### 9.1 Shape Computation

**File: `src/features/head-editor/engine/shape-computation.ts`**

Linear shape propagation (simplified from BlockDL's DAG-based `shape-computation.ts`):

```typescript
export interface ShapeComputationResult {
  shapes: ShapeResult[];
  isValid: boolean;
}

/**
 * Propagates shapes through a sequential list of layers.
 * Much simpler than BlockDL's DAG version — no topological sort needed.
 */
export function computeHeadShapes(
  layers: HeadLayerInstance[],
  backboneOutputShape: number[],
): ShapeComputationResult;
```

Algorithm:

1. Start with `backboneOutputShape` (e.g., `[12544]` for v1, `[1280]` for v2)
2. For each layer in order:
   a. Get layer definition from `headLayerDefinitions`
   b. Call `validateInputs(currentShape, params)` — if invalid, record error
   c. Call `computeShape(currentShape, params)` — update `currentShape`
   d. Store `{ layerId, outputShape, error? }` in result

### 9.2 Layer-to-TFJS Converter

**File: `src/features/head-editor/engine/layer-builder.ts`**

Converts `HeadLayerInstance` → `tf.layers.Layer`:

```typescript
/**
 * Converts a single HeadLayerInstance to a TFJS layer.
 * This replaces BlockDL's generateCode — we execute directly instead.
 */
export function buildTfjsLayer(
  instance: HeadLayerInstance,
  isFirstLayer: boolean,
  inputShape?: number[],
): tf.layers.Layer;

/**
 * Converts an entire HeadConfig into a tf.Sequential model.
 * This replaces the hardcoded createClassifierHead() in engine/train.ts.
 */
export function buildHeadFromConfig(
  config: HeadConfig,
  inputSize: number,
  numClasses: number,
  seed?: prng,
): tf.Sequential;
```

The `buildTfjsLayer` function maps:

| HeadLayerInstance type | TFJS call                                                                         |
| ---------------------- | --------------------------------------------------------------------------------- |
| `Dense`                | `tf.layers.dense({ units, activation, useBias, inputShape?, kernelInitializer })` |
| `Dropout`              | `tf.layers.dropout({ rate })`                                                     |
| `BatchNormalization`   | `tf.layers.batchNormalization({ axis, momentum, epsilon, center, scale })`        |
| `Activation`           | `tf.layers.activation({ activation })`                                            |
| `Flatten`              | `tf.layers.flatten({})`                                                           |

The `buildHeadFromConfig` function:

1. Creates a `tf.sequential()`
2. Iterates `config.layers` calling `buildTfjsLayer()` for each
3. Appends a final `tf.layers.dense({ units: numClasses, activation: 'softmax' })` as the output layer (always present, not user-editable)
4. Returns the sequential model

### 9.3 Default Head Config

**File: `src/features/head-editor/engine/default-config.ts`**

Provides the default head configuration that matches the current hardcoded head:

```typescript
/**
 * Default head config: matches the original TM Image 2-layer Dense head.
 * Users can start from this and modify it visually.
 */
export function createDefaultHeadConfig(denseUnits?: number): HeadConfig {
  return {
    layers: [
      {
        id: "default-dense-1",
        type: "Dense",
        params: {
          units: denseUnits ?? 128,
          activation: "relu",
          use_bias: "true",
        },
      },
    ],
  };
  // Note: the final softmax Dense layer is always added by buildHeadFromConfig
}
```

### 9.4 Integration with engine/train.ts

**File: `src/features/teachable-image/engine/train.ts`** (modify existing)

Update `trainClassifier` to accept an optional `HeadConfig`:

```typescript
export const trainClassifier = async (
  truncatedModel: tf.LayersModel,
  examples: Float32Array[][],
  numClasses: number,
  params: TrainingParameters,
  validationFraction: number,
  callbacks?: CustomCallbackArgs,
  seed?: prng,
  headConfig?: HeadConfig, // ← NEW: optional visual editor config
) => {
  // ...existing dataset creation...

  const trainingModel = headConfig
    ? buildHeadFromConfig(headConfig, inputSize, numClasses, seed)
    : createClassifierHead(inputSize, numClasses, params.denseUnits, seed);

  // ...rest unchanged...
};
```

This is backward-compatible: if `headConfig` is not provided, the original hardcoded head is used.

### 9.5 Tests

**File: `src/features/head-editor/engine/__tests__/shape-computation.test.ts`**

- Test: single Dense layer computes correct output shape
- Test: Dense → Dropout propagates shape through dropout unchanged
- Test: Dense → BatchNorm → Dense chain computes correctly
- Test: Flatten reduces multi-dimensional input
- Test: invalid input shape produces error (e.g., 3D into Dense)
- Test: empty layers list returns backbone shape directly

**File: `src/features/head-editor/engine/__tests__/layer-builder.test.ts`**

- Test: buildTfjsLayer creates Dense with correct units
- Test: buildTfjsLayer creates Dropout with correct rate
- Test: buildTfjsLayer creates BatchNormalization with params
- Test: buildTfjsLayer creates Activation layer
- Test: buildTfjsLayer creates Flatten layer
- Test: buildHeadFromConfig creates sequential model with correct output shape
- Test: buildHeadFromConfig always appends softmax output layer
- Test: buildHeadFromConfig with default config matches createClassifierHead behavior
- Test: model from buildHeadFromConfig can predict (output shape = numClasses)

**File: `src/features/head-editor/engine/__tests__/default-config.test.ts`**

- Test: default config has single Dense layer with relu activation
- Test: buildHeadFromConfig(defaultConfig) produces same architecture as createClassifierHead

### 9.6 Deliverables

- [ ] `src/features/head-editor/engine/shape-computation.ts`
- [ ] `src/features/head-editor/engine/layer-builder.ts`
- [ ] `src/features/head-editor/engine/default-config.ts`
- [ ] Modified `src/features/teachable-image/engine/train.ts` with optional `HeadConfig`
- [ ] All engine tests passing

---

## Phase 10: Head Editor — UI

> **Effort**: 2-3 days
> **Depends on**: Phase 9
> **Goal**: Build the visual editor UI that lets users design classifier head architectures.

### 10.1 Dependencies to Install

```bash
npm install zustand lucide-react
```

**Not installing (Phase 10 simplification):**

- `@xyflow/react` — the sequential head editor uses a list-based UI, not a graph canvas
- `graphlib` — no DAG traversal needed for sequential models
- `shadcn/ui` — use native HTML + Tailwind directly for now

### 10.2 Head Editor Store

**File: `src/features/head-editor/store/head-editor-store.ts`**

Zustand store managing the head configuration and shape state:

```typescript
import { create } from "zustand";

interface HeadEditorState {
  // Configuration
  config: HeadConfig;
  backboneOutputShape: number[];

  // Computed state
  shapes: ShapeResult[];
  isValid: boolean;

  // Actions
  addLayer: (type: string, index?: number) => void;
  removeLayer: (layerId: string) => void;
  moveLayer: (layerId: string, direction: "up" | "down") => void;
  updateLayerParams: (layerId: string, params: Record<string, unknown>) => void;
  setBackboneOutputShape: (shape: number[]) => void;
  resetToDefault: () => void;

  // Undo/redo (from BlockDL pattern)
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}
```

### 10.3 UI Components

**File: `src/features/head-editor/components/HeadEditor.tsx`**

Main editor component — a vertical list of layer cards:

```
┌──────────────────────────────────────────┐
│  Backbone Output: [1280]                  │  ← Read-only, from backbone definition
├──────────────────────────────────────────┤
│  ┌────────────────────────────────────┐  │
│  │ 🧱 Dense  units=128 activation=relu│  │  ← Draggable, editable layer card
│  │    Output: [128]                    │  │
│  │    [Edit] [Delete] [↑] [↓]         │  │
│  └────────────────────────────────────┘  │
│                                          │
│  ┌────────────────────────────────────┐  │
│  │ 🛡️ Dropout  rate=0.5              │  │
│  │    Output: [128]                    │  │
│  │    [Edit] [Delete] [↑] [↓]         │  │
│  └────────────────────────────────────┘  │
│                                          │
│  [ + Add Layer ]                         │  ← Opens layer palette
├──────────────────────────────────────────┤
│  Softmax Output: [numClasses]             │  ← Always present, not editable
└──────────────────────────────────────────┘
```

**File: `src/features/head-editor/components/LayerCard.tsx`**

Individual layer card in the sequence:

- Shows layer icon, type, and key parameters as chips (BlockDL pattern)
- Shows computed output shape
- Shows shape error in red if invalid
- Click to expand inline parameter editor
- Delete button (with guard: at least 1 layer required)
- Move up/down buttons for reordering

**File: `src/features/head-editor/components/LayerParamEditor.tsx`**

Parameter editing form (adapted from BlockDL's `LayerNode.tsx` popover):

- Auto-generates form fields from `ParameterDefinition[]`
- Number inputs with min/max validation
- Select dropdowns for activation functions, etc.
- Conditional visibility via `showWhen`
- Live shape recomputation on param change

**File: `src/features/head-editor/components/LayerPalette.tsx`**

Layer type selector (simplified from BlockDL's `BlockPalette.tsx`):

- Shows available layer types grouped by category
- Category-colored cards with icons and descriptions
- Click to add layer at the selected position
- Search/filter by type name

### 10.4 Integration with App.tsx

Add the head editor as a collapsible section in the training workflow:

```tsx
// In App.tsx — between training params and the Train button
<details>
  <summary>Model Architecture (Advanced)</summary>
  <HeadEditor
    backboneOutputShape={backboneOutputShape}
    numClasses={labels.length}
    onChange={(config) => setHeadConfig(config)}
  />
</details>
```

### 10.5 Tests

**File: `src/features/head-editor/store/__tests__/head-editor-store.test.ts`**

- Test: initial state has default config with 1 Dense layer
- Test: addLayer appends layer to config
- Test: removeLayer removes by ID
- Test: moveLayer swaps positions correctly
- Test: updateLayerParams updates specific layer
- Test: shapes recompute on any config change
- Test: undo reverses last action
- Test: redo restores undone action
- Test: resetToDefault restores initial config

**Component tests (Vitest + jsdom):**

- Test: HeadEditor renders all layers in config
- Test: HeadEditor shows backbone output shape
- Test: LayerCard displays layer type and parameters
- Test: LayerCard shows shape error when present
- Test: LayerPalette shows all available layer types
- Test: LayerParamEditor renders correct input types per definition

### 10.6 Deliverables

- [ ] `src/features/head-editor/store/head-editor-store.ts`
- [ ] `src/features/head-editor/components/HeadEditor.tsx`
- [ ] `src/features/head-editor/components/LayerCard.tsx`
- [ ] `src/features/head-editor/components/LayerParamEditor.tsx`
- [ ] `src/features/head-editor/components/LayerPalette.tsx`
- [ ] Modified `src/App.tsx` with head editor integration
- [ ] All store and component tests passing
- [ ] `zustand` and `lucide-react` installed

---

## Phase 11: Integration & Polish

> **Effort**: 1 day
> **Depends on**: Phase 10
> **Goal**: End-to-end validation, performance, and UX polish.

### 11.1 End-to-End Flow

Validate the complete workflow:

1. User loads backbone → backbone output shape displayed in editor
2. User designs head architecture visually (add Dense, Dropout layers)
3. User captures training examples via webcam
4. User clicks Train → engine builds model from `HeadConfig` → trains → reports accuracy
5. User runs live predictions with custom head architecture

### 11.2 Performance

- Code-split TFJS into a separate chunk (dynamic `import()`)
- Lazy-load the head editor component (only loaded when user opens advanced section)
- Verify bundle size with `vite build`

### 11.3 Accessibility

- Keyboard navigation for layer reordering (arrow keys)
- ARIA labels on all editor controls
- Focus management when adding/removing layers
- Screen reader announcements for shape validation results

### 11.4 Error Handling

- Graceful fallback to default head if custom config is invalid
- Clear error messages for shape mismatches
- Prevent training with invalid head configuration
- Handle edge cases: 0 layers, all layers removed, etc.

### 11.5 Deliverables

- [ ] End-to-end workflow tested manually
- [ ] TFJS code-split into separate chunk
- [ ] Head editor lazy-loaded
- [ ] All tests passing (`npx vitest run`)
- [ ] Build passing (`npm run build`)
- [ ] No accessibility violations in editor

---

## Decision Log (continued)

| #   | Decision                                                           | Rationale                                                                                       | Date       |
| --- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- | ---------- |
| 11  | Sequential editor, not DAG editor                                  | Classifier heads are linear; DAG adds complexity without benefit                                | 2026-03-01 |
| 12  | Subset of 5 layers only                                            | Dense, Dropout, BatchNorm, Activation, Flatten are the only layers relevant to classifier heads | 2026-03-01 |
| 13  | `computeShape(inputShape: number[])` not `inputShapes: number[][]` | Sequential = single input; simplifies the interface                                             | 2026-03-01 |
| 14  | No `generateCode` in head definitions                              | We execute directly via TFJS; code gen is a BlockDL feature not needed here                     | 2026-03-01 |
| 15  | Final softmax layer always auto-appended                           | Users shouldn't be able to break the classification output; it's not editable                   | 2026-03-01 |
| 16  | `headConfig` parameter is optional in `trainClassifier`            | Backward-compatible: existing code works without visual editor                                  | 2026-03-01 |
| 17  | No `@xyflow/react` or `graphlib` for initial version               | List-based editor is sufficient for sequential models; can add graph canvas later               | 2026-03-01 |
| 18  | Zustand for editor state, not React state                          | Undo/redo, derived state, and cross-component access require a store                            | 2026-03-01 |

---

## Phase 8+ File Structure

```
src/
├── features/
│   ├── teachable-image/              # Existing (Phases 0-7)
│   │   └── engine/train.ts           # Modified: accepts optional HeadConfig
│   │
│   └── head-editor/                  # New feature module (Phases 8-11)
│       ├── index.ts                  # Feature barrel export
│       │
│       ├── types.ts                  # HeadLayerDefinition, HeadLayerInstance, HeadConfig, ShapeResult
│       │
│       ├── definitions/              # ← Layer definitions (ported from BlockDL)
│       │   ├── head-layer-definitions.ts  # Dense, Dropout, BatchNorm, Activation, Flatten
│       │   ├── categories.ts              # Category colors/styling (subset of BlockDL)
│       │   └── parameters.ts              # getDefaultParams, validateParameterValues
│       │
│       ├── engine/                   # Runtime engine
│       │   ├── shape-computation.ts  # Linear shape propagation
│       │   ├── layer-builder.ts      # HeadConfig → tf.Sequential
│       │   └── default-config.ts     # Default head matching original TM Image
│       │
│       ├── store/                    # State management
│       │   └── head-editor-store.ts  # Zustand store with undo/redo
│       │
│       └── components/               # React UI
│           ├── HeadEditor.tsx        # Main editor: layer list + palette
│           ├── LayerCard.tsx         # Individual layer in sequence
│           ├── LayerParamEditor.tsx  # Parameter editing form
│           └── LayerPalette.tsx      # Layer type selector
```
