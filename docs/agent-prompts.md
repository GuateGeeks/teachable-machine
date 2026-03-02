# Agent Prompts — Phase-by-Phase Implementation

> **How to use**: Copy each prompt into a **new Agent Mode session** (Copilot or OpenCode).
> **Model**: Use **Claude Sonnet 4** for most phases. Notes indicate when to switch.
> **Rule**: One phase per session. Review output before starting next phase.
> **Always start a fresh session** for each phase to avoid context pollution.

---

## Phase 0 — TFJS Compatibility Spike

> **Model**: Claude Sonnet 4 (switch to o3 if you hit TFJS loading issues)
> **Gate**: If this fails, stop and reassess before continuing.

```
Read `plan.md` section §6 (Phase 0: TFJS Compatibility Spike).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`, a Vite + React + TypeScript project.

Do the following steps in order:

1. Install dependencies:
   - `@tensorflow/tfjs` (latest)
   - `vitest` and `@vitest/coverage-v8` as dev dependencies

2. Create `vitest.config.ts` at the project root:
   - environment: 'jsdom'
   - globals: true
   - include: ['src/**/*.test.ts', 'src/**/*.test.tsx']
   - testTimeout: 60000 (TFJS ops are slow)

3. Add a `"test"` script to `package.json`: `"vitest"`

4. Create the spike test file at `src/spike/tfjs-compat.test.ts` that verifies:
   a. MobileNet v1 (alpha 0.25) loads from:
      `https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json`
   b. MobileNet v2 (alpha 0.35) loads from:
      `https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top/model.json`
   c. `getLayer('conv_pw_13_relu')` works on the v1 model
   d. `getLayer('out_relu')` works on the v2 model
   e. A truncated v1 model (with Flatten added) can predict on a dummy tensor of shape [1, 224, 224, 3]
   f. A truncated v2 model (with GlobalAveragePooling2D added) can predict on a dummy tensor of shape [1, 224, 224, 3]
   g. No tensor memory leaks (check tf.memory().numTensors before/after)

   Important: These are integration tests that require network access. Use `describe` blocks to group v1 and v2 tests. Use `afterAll` to dispose models.

5. Run the tests with `npx vitest run` and fix any issues.

6. Create `docs/spike-tfjs-results.md` documenting:
   - Which TFJS version was installed
   - Whether both model URLs loaded successfully
   - Whether layer extraction worked
   - Whether prediction worked
   - Any compatibility issues found
   - Decision: which TFJS version to use going forward

Reference the original model loading code in:
- `teachablemachine-community/libraries/image/src/custom-mobilenet.ts` (lines 96-136 for URL construction, lines 289-309 for loadTruncatedMobileNet)

Run `npx vitest run` at the end and make sure all tests pass. If tests fail due to TFJS issues, document the failure and try pinning to an older TFJS version (try 4.x, then 3.x).
```

---

## Phase 1 — Foundation: Types & Definitions

> **Model**: Claude Sonnet 4
> **Depends on**: Phase 0 must pass

```
Read `plan.md` section §7 (Phase 1: Foundation — Types & Definitions).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`, a Vite + React + TypeScript project. Vitest is already configured from Phase 0.

Your task is to create the type system and definition files for the teachable-image feature. These definitions are the SINGLE SOURCE OF TRUTH — everything else in the project will read from them.

Study the BlockDL pattern first by reading:
- `blockdl/src/lib/layer-definitions.ts` (first 120 lines — the type definitions and interface shapes)
- `blockdl/src/lib/layers/parameters.ts` (how definitions drive form specs)
- `blockdl/src/lib/categories.ts` (how definitions drive categorization)

Study the original TM Image source to understand what values to extract:
- `teachablemachine-community/libraries/image/src/custom-mobilenet.ts` (constants, Metadata interface, ModelOptions, parseModelOptions, isAlphaValid)
- `teachablemachine-community/libraries/image/src/teachable-mobilenet.ts` (TrainingParameters interface, VALIDATION_FRACTION)

Now create these files:

1. `src/features/teachable-image/types/definitions.ts`
   - ParameterDefinition interface (match BlockDL's shape exactly)
   - SelectOption interface
   - BackboneDefinition interface (id, metadata, parameters, resolveCheckpointUrl, trainingLayerName, postTruncation, inputSize, defaultAlpha)
   - TrainingDefinition interface
   - PreprocessingDefinition interface

2. `src/features/teachable-image/types/metadata.ts`
   - Metadata interface (port from original, use strict types, no `{}` — use `Record<string, unknown>`)
   - ModelOptions interface

3. `src/features/teachable-image/types/predictions.ts`
   - Prediction interface (className + probability)
   - ClassifierInputSource type (HTMLImageElement | HTMLCanvasElement | HTMLVideoElement | ImageBitmap)
   - TrainingParameters interface (denseUnits, epochs, learningRate, batchSize)

4. `src/features/teachable-image/types/index.ts`
   - Barrel export of all types

5. `src/features/teachable-image/definitions/backbone-definitions.ts`
   - `backboneDefinitions` record with two entries: `mobilenet_v1` and `mobilenet_v2`
   - Each has parameters (alpha select with valid options), resolveCheckpointUrl function, trainingLayerName, postTruncation, inputSize (224)
   - Port the exact URL construction logic from original `parseModelOptions()` including the "1.00" → "1.0" edge case for v1
   - Export a `getBackboneDefinition(id: string)` helper function

6. `src/features/teachable-image/definitions/training-definitions.ts`
   - `trainingDefinition` object with:
     - parameters: epochs (default 50), batchSize (default 16), learningRate (default 0.001), denseUnits (default 100)
     - validationFraction: 0.15
     - headArchitecture: 'two_layer_dense'
   - All parameters have validation (min/max) and descriptions

7. `src/features/teachable-image/definitions/preprocessing-definitions.ts`
   - IMAGE_SIZE = 224
   - NORMALIZATION config: { divisor: 127, offset: 1 }
   - Default preprocessing definition object

8. `src/features/teachable-image/definitions/index.ts`
   - Barrel export of all definitions

Now write tests FIRST, then implement:

9. `src/features/teachable-image/definitions/__tests__/backbone-definitions.test.ts`
   - Both mobilenet_v1 and mobilenet_v2 exist
   - v1 resolves correct URL for each valid alpha (0.25, 0.50, 0.75, 1.0) — note the 1.00→1.0 edge case
   - v2 resolves correct URL for each valid alpha (0.35, 0.50, 0.75, 1.0)
   - v1 uses 'conv_pw_13_relu' training layer, 'flatten' post-truncation
   - v2 uses 'out_relu' training layer, 'globalAveragePooling2d' post-truncation
   - All parameters have valid defaults
   - All select options have non-empty values and labels
   - getBackboneDefinition returns correct definition or undefined

10. `src/features/teachable-image/definitions/__tests__/training-definitions.test.ts`
    - All 4 training parameters exist
    - All have sensible defaults
    - Validation ranges are reasonable
    - validationFraction is 0.15

Run `npx vitest run` and ensure all tests pass. Fix any TypeScript errors. Use `import type` for type-only imports.
```

---

## Phase 2 — Preprocessing & IO

> **Model**: Claude Sonnet 4

```
Read `plan.md` section §8 (Phase 2: Preprocessing & IO).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phase 0 and Phase 1 are complete — types and definitions exist in `src/features/teachable-image/`.

Your task is to port the image preprocessing utilities and metadata IO from the original library into the new structure as pure functions.

Study the original source files carefully:
- `teachablemachine-community/libraries/image/src/utils/canvas.ts` (cropTo, resize, resizeMaxTo, resizeMinTo)
- `teachablemachine-community/libraries/image/src/utils/tf.ts` (capture, cropTensor)
- `teachablemachine-community/libraries/image/src/custom-mobilenet.ts` (fillMetadata, isMetadata, processMetadata — lines 61-153)

Now create these files:

1. `src/features/teachable-image/preprocessing/crop.ts`
   - Port `cropTo()` — center crop + scale to square. Keep exact same logic.
   - Port `resize()` — scale helper
   - Do NOT port `resizeMinTo` and `resizeMaxTo` (unused in the pipeline)
   - Fix: proper null check on `canvas.getContext('2d')` — throw Error if null instead of using `!`
   - Use the Drawable type: `HTMLImageElement | HTMLCanvasElement | HTMLVideoElement | ImageBitmap`

2. `src/features/teachable-image/preprocessing/capture.ts`
   - Port `capture()` — fromPixels → crop tensor → expand dims → normalize to [-1, 1]
   - Port `cropTensor()` — tensor center crop with optional grayscale
   - Import `@tensorflow/tfjs` (use the version installed in Phase 0)
   - Use `tf.tidy()` for memory safety
   - Import normalization constants from `definitions/preprocessing-definitions.ts`

3. `src/features/teachable-image/preprocessing/index.ts`
   - Barrel export

4. `src/features/teachable-image/io/metadata.ts`
   - Port `fillMetadata()` — fills optional fields with defaults
   - Port `isMetadata()` — type guard (check for labels array)
   - Port `processMetadata()` — handles string URL (fetch) or Metadata object
   - Import Metadata type from `types/metadata.ts`
   - Import version from package.json or use a constant (do NOT create version.ts)
   - Use strict typing: no `any`, use `unknown` + type guards

5. `src/features/teachable-image/io/index.ts`
   - Barrel export

Now write tests:

6. `src/features/teachable-image/preprocessing/__tests__/crop.test.ts`
   - Note: Canvas APIs need jsdom. If `document.createElement('canvas')` doesn't work in jsdom, mock it or skip with a note.
   - Test: cropTo returns a canvas element
   - Test: cropTo output has correct dimensions (size × size)
   - Test: resize scales correctly

7. `src/features/teachable-image/preprocessing/__tests__/capture.test.ts`
   - Test: capture returns tensor of shape [1, H, W, 3] (may need to mock canvas)
   - Test: capture with grayscale returns shape [1, H, W, 1]
   - Test: tensor values are in range [-1, 1] after normalization
   - Test: no tensor leaks (tf.memory().numTensors check before/after with tf.tidy)
   - If DOM mocking is complex, mark these as integration tests with `.skip` and a TODO

8. `src/features/teachable-image/io/__tests__/metadata.test.ts`
   - Test: fillMetadata provides defaults for missing fields (packageVersion, timeStamp, labels, imageSize)
   - Test: fillMetadata preserves existing fields
   - Test: isMetadata returns true for object with labels array
   - Test: isMetadata returns false for null, undefined, object without labels
   - Test: processMetadata with Metadata object returns filled metadata
   - Test: processMetadata with URL string (mock global.fetch) fetches and returns metadata
   - Test: processMetadata throws on invalid input

Run `npx vitest run` and ensure all tests pass. If DOM/Canvas tests are problematic in jsdom, mark them with `.skip` and add a `// TODO: requires browser environment` comment. Do NOT delete them.
```

---

## Phase 3 — Engine: Load & Predict

> **Model**: Claude Sonnet 4

```
Read `plan.md` section §9 (Phase 3: Engine — Load & Predict).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phases 0-2 are complete.

Your task is to implement the runtime engine that reads backbone definitions and executes TFJS operations for model loading and prediction.

Study the original source:
- `teachablemachine-community/libraries/image/src/custom-mobilenet.ts` (loadTruncatedMobileNet, load, loadFromFiles, CustomMobileNet.predict, CustomMobileNet.predictTopK, getTopKClasses)

Study the definitions you created in Phase 1:
- `src/features/teachable-image/definitions/backbone-definitions.ts`
- `src/features/teachable-image/types/definitions.ts` (BackboneDefinition interface)

Now create these files:

1. `src/features/teachable-image/engine/backbone-loader.ts`
   - `loadBackbone(definition: BackboneDefinition, params: Record<string, unknown>): Promise<tf.Sequential>`
   - Reads `definition.resolveCheckpointUrl(params)` to get URL
   - Loads with `tf.loadLayersModel(url)`
   - Gets layer with `mobilenet.getLayer(definition.trainingLayerName)`
   - Truncates: `tf.model({ inputs, outputs: layer.output })`
   - Wraps in sequential and adds post-truncation layer based on `definition.postTruncation`
   - This is the KEY function that demonstrates the definition-driven pattern — it contains NO model-specific logic

2. `src/features/teachable-image/engine/predictor.ts`
   - `predict(model: tf.LayersModel, image: ClassifierInputSource, metadata: Metadata, flipped?: boolean): Promise<Prediction[]>`
     - Crops image using `cropTo()` from preprocessing
     - Captures tensor using `capture()` from preprocessing
     - Runs `model.predict()`
     - Maps values to Prediction[] with className from metadata.labels
     - Disposes tensors properly
   - `predictTopK(model: tf.LayersModel, image: ClassifierInputSource, metadata: Metadata, maxPredictions?: number, flipped?: boolean): Promise<Prediction[]>`
     - Same preprocessing
     - Sorts by probability descending
     - Returns top K results
   - Both are PURE FUNCTIONS (no class, no state)

3. `src/features/teachable-image/io/model-loader.ts`
   - `loadModel(modelUrl: string, metadata?: string | Metadata): Promise<{ model: tf.LayersModel; metadata: Metadata }>`
     - Loads model with `tf.loadLayersModel(modelUrl)`
     - Processes metadata with `processMetadata()` from io/metadata.ts
   - `loadModelFromFiles(modelFile: File, weightsFile: File, metadataFile: File): Promise<{ model: tf.LayersModel; metadata: Metadata }>`
     - Loads with `tf.io.browserFiles([modelFile, weightsFile])`
     - Reads metadata file as JSON

4. `src/features/teachable-image/engine/index.ts`
   - Barrel export

Now write tests:

5. `src/features/teachable-image/engine/__tests__/backbone-loader.test.ts`
   - Test: loadBackbone with v1 definition returns a sequential model (integration test, needs network)
   - Test: loadBackbone with v2 definition returns a sequential model (integration test, needs network)
   - Test: v1 output shape is a flat vector (not [7, 7, ...])
   - Test: v2 output shape is a flat vector
   - Test: loadBackbone with invalid definition throws
   - Mark integration tests clearly. They're slow (30s+). Consider using `describe.skipIf` if no network.

6. `src/features/teachable-image/engine/__tests__/predictor.test.ts`
   - Test: predict returns array with length equal to metadata.labels.length
   - Test: predict probabilities are numbers between 0 and 1
   - Test: predictTopK returns at most maxPredictions results
   - Test: predictTopK results are sorted by probability descending
   - Test: no tensor leaks (tf.memory check)
   - These need a loaded model — either mock tf.LayersModel or use a real model from the spike

7. `src/features/teachable-image/io/__tests__/model-loader.test.ts`
   - Test: loadModel returns model and metadata objects
   - Test: loadModel with string metadata URL fetches it (mock fetch)
   - Test: loadModel with Metadata object uses it directly

Run `npx vitest run` and ensure all tests pass. Integration tests that need network can be in a separate describe block marked with a comment.
```

---

## Phase 4 — Engine: Train

> **Model**: Claude Sonnet 4

````
Read `plan.md` section §10 (Phase 4: Engine — Train).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phases 0-3 are complete.

Your task is to implement the training pipeline: sample collection, dataset building, head construction, and training loop.

Study the original source carefully:
- `teachablemachine-community/libraries/image/src/teachable-mobilenet.ts` (entire file — all training logic)

Study the definitions from Phase 1:
- `src/features/teachable-image/definitions/training-definitions.ts`

Now create these files:

1. `src/features/teachable-image/data/shuffle.ts`
   - Port `fisherYates()` from original teachable-mobilenet.ts (lines 65-84)
   - Keep `seedrandom` dependency: `npm install seedrandom && npm install -D @types/seedrandom`
   - Generic type signature: works with Float32Array[] or Sample[]
   - Pure function, returns new array (does not mutate)

2. `src/features/teachable-image/data/sample-store.ts`
   - Interface and factory function (NOT a class):
     ```
     createSampleStore(): SampleStore
     ```
   - SampleStore has:
     - `examples: Float32Array[][]` — per-class activation arrays
     - `totalSamples: number`
     - `addExample(classIndex: number, activation: Float32Array): void`
     - `prepareDataset(numClasses: number): void` — initializes empty arrays per class
     - `getClassSampleCount(classIndex: number): number`
     - `reset(): void`

3. `src/features/teachable-image/data/dataset-builder.ts`
   - `buildDatasets(examples, numClasses, validationFraction, seed?): DatasetSplit`
   - Port `convertToTfDataset()` from original as a PURE FUNCTION
   - FIX THE BUG: Original uses `for (const classes in this.examples)` and checks `classes.length` which checks string index length, NOT sample count. Fix this:
     ```typescript
     // WRONG (original):
     for (const classes in this.examples) {
       if (classes.length === 0) { ... }  // checks "0".length, "1".length — always > 0
     }
     // CORRECT:
     for (let i = 0; i < examples.length; i++) {
       if (examples[i].length === 0) {
         throw new Error(`Class ${i} has no examples`);
       }
     }
     ```
   - DatasetSplit type: `{ trainDataset: tf.data.Dataset<TensorContainer>; validationDataset: tf.data.Dataset<TensorContainer> }`

4. `src/features/teachable-image/engine/head-builder.ts`
   - `buildClassifierHead(inputSize, numClasses, denseUnits, seed?): tf.Sequential`
   - Extracts the head construction from original train() method (lines 311-327)
   - Two Dense layers: (denseUnits, relu) → (numClasses, softmax)
   - Uses varianceScaling initializer (with optional seed)

5. `src/features/teachable-image/engine/trainer.ts`
   - `trainModel(truncatedModel, datasets, params, numClasses, callbacks?, seed?): Promise<TrainingResult>`
     - Builds head with head-builder
     - Compiles with Adam optimizer + categoricalCrossentropy
     - Fits on dataset
     - Joins truncated + head into final sequential model
     - Disposes optimizer
     - Returns { model, history }
   - `createStopTrainingController(): { stop: () => Promise<void>; apply: (model: tf.LayersModel) => void }`
     - Replaces the original's stopTraining() method pattern
   - `calculateAccuracyPerClass(trainingModel, validationDataset): Promise<{ reference: tf.Tensor; predictions: tf.Tensor }>`
     - Port from original (lines 423-473)
     - Fix tensor disposal for intermediate batches

6. `src/features/teachable-image/data/index.ts` — barrel export
7. Update `src/features/teachable-image/engine/index.ts` — add new exports

Now write tests:

8. `src/features/teachable-image/data/__tests__/shuffle.test.ts`
   - Test: shuffle preserves array length
   - Test: shuffle with seed is deterministic (same seed → same output)
   - Test: shuffle without seed produces different order (run twice, compare — probabilistic)
   - Test: shuffle does not mutate original array

9. `src/features/teachable-image/data/__tests__/sample-store.test.ts`
   - Test: prepareDataset creates correct number of empty arrays
   - Test: addExample stores activation in correct class
   - Test: totalSamples increments
   - Test: getClassSampleCount returns accurate count
   - Test: reset clears everything

10. `src/features/teachable-image/data/__tests__/dataset-builder.test.ts`
    - Test: builds train and validation datasets
    - Test: throws if any class has 0 examples (the bug fix!)
    - Test: validation split is approximately correct fraction
    - Test: works with seedrandom for deterministic splits

11. `src/features/teachable-image/engine/__tests__/head-builder.test.ts`
    - Test: builds model with 2 layers
    - Test: output units match numClasses
    - Test: input shape matches inputSize
    - Test: with seed, initialization is deterministic

12. `src/features/teachable-image/engine/__tests__/trainer.test.ts`
    - Test: trainModel produces a joint model that can predict
    - Test: output shape of joint model is [null, numClasses]
    - Test: callbacks are invoked (mock onEpochEnd)
    - These are integration tests — use small fake data (e.g., 3 classes, 5 samples each, tiny denseUnits=4, 1 epoch)

Install seedrandom first: `npm install seedrandom && npm install -D @types/seedrandom`

Run `npx vitest run` and ensure all tests pass.
````

---

## Phase 5 — Facade & Backward Compatibility

> **Model**: Claude Sonnet 4

````
Read `plan.md` section §11 (Phase 5: Facade & Backward Compatibility).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phases 0-4 are complete.

Your task is to create thin wrapper classes that provide the EXACT same public API as the original `@teachablemachine/image` library, but internally delegate to the engine functions and definitions you built in Phases 1-4.

Study the original public API surface:
- `teachablemachine-community/libraries/image/src/index.ts` (all exports)
- `teachablemachine-community/libraries/image/src/custom-mobilenet.ts` (CustomMobileNet class — all public methods)
- `teachablemachine-community/libraries/image/src/teachable-mobilenet.ts` (TeachableMobileNet class — all public methods)

Now create these files:

1. `src/features/teachable-image/facade/custom-mobilenet.ts`
   - Class `CustomMobileNet` with constructor `(model: tf.LayersModel, metadata: Partial<Metadata>)`
   - Public methods (delegate to engine functions):
     - `predict(image, flipped?)` → delegates to `engine/predictor.ts predict()`
     - `predictTopK(image, maxPredictions?, flipped?)` → delegates to `engine/predictor.ts predictTopK()`
     - `getTotalClasses()` → reads model output shape
     - `getClassLabels()` → reads metadata.labels
     - `getMetadata()` → returns metadata
     - `dispose()` → disposes model AND truncatedModel (with null safety — FIX original bug where dispose crashes if truncatedModel is undefined)
   - Static getter `EXPECTED_IMAGE_SIZE` returns 224
   - Export standalone functions:
     - `load(modelUrl, metadata?)` → uses `io/model-loader.ts`, returns CustomMobileNet instance
     - `loadFromFiles(model, weights, metadata)` → uses `io/model-loader.ts`, returns CustomMobileNet instance
     - `loadTruncatedMobileNet(modelOptions?)` → uses `engine/backbone-loader.ts` with definitions

2. `src/features/teachable-image/facade/teachable-mobilenet.ts`
   - Class `TeachableMobileNet` extends facade `CustomMobileNet`
   - Constructor takes truncated model + metadata
   - Internally creates: SampleStore, optionally DatasetBuilder
   - Public methods (delegate to data/ and engine/ modules):
     - `addExample(className, sample)` → runs sample through truncated model, stores activation via sample-store
     - `predict(image, flipped?)` → checks isTrained, delegates to super
     - `predictTopK(image, maxPredictions?, flipped?)` → checks isTrained, delegates to super
     - `prepare()` → validates samples, builds datasets via dataset-builder (with bug fix)
     - `train(params, callbacks?)` → delegates to engine/trainer.ts
     - `save(handlerOrURL, config?)` → delegates to model.save()
     - `setLabels(labels)`, `setLabel(index, label)`, `getLabels()`, `getLabel(index)`
     - `setName(name)`, `getName()`
     - `stopTraining()` → delegates to trainer stop controller
     - `dispose()` → disposes training model + calls super.dispose()
     - `setSeed(seed)` → creates seedrandom instance
     - `calculateAccuracyPerClass()` → delegates to trainer
     - `prepareDataset()` → initializes sample store arrays
   - Getters: `isTrained`, `isPrepared`, `numClasses`
   - Export standalone function:
     - `createTeachable(metadata, modelOptions?)` → loads truncated mobilenet, returns TeachableMobileNet instance

3. `src/features/teachable-image/facade/index.ts`
   - Export EXACTLY these symbols (matching original index.ts):
     ```typescript
     export { Metadata, IMAGE_SIZE, ClassifierInputSource, CustomMobileNet, load, loadFromFiles, loadTruncatedMobileNet } from './custom-mobilenet';
     export { TeachableMobileNet, createTeachable } from './teachable-mobilenet';
     export { Webcam } from '../input/webcam';
     ```
   - Note: Webcam doesn't exist yet (Phase 6). Export it with a `// TODO: implement in Phase 6` comment or create a placeholder.

4. `src/features/teachable-image/index.ts`
   - Feature barrel that re-exports from facade/index.ts
   - Also exports definitions for consumers who want the definition-driven API directly

Now write tests:

5. `src/features/teachable-image/facade/__tests__/api-compatibility.test.ts`
   - Test: CustomMobileNet class exists and has expected methods (predict, predictTopK, getTotalClasses, getClassLabels, getMetadata, dispose)
   - Test: TeachableMobileNet class exists and has expected methods (addExample, train, prepare, setLabels, getLabels, setName, getName, stopTraining, setSeed, prepareDataset, calculateAccuracyPerClass)
   - Test: load function exists and is callable
   - Test: loadFromFiles function exists and is callable
   - Test: loadTruncatedMobileNet function exists and is callable
   - Test: createTeachable function exists and is callable
   - Test: IMAGE_SIZE equals 224
   - Test: CustomMobileNet.EXPECTED_IMAGE_SIZE equals 224
   - Test: dispose() does not throw when truncatedModel is undefined (bug fix verification)
   - These are mostly structural/shape tests, not integration tests

Run `npx vitest run` and ensure all tests pass.
````

---

## Phase 6 — Webcam & UI Components

> **Model**: Claude Sonnet 4

````
Read `plan.md` section §12 (Phase 6: Webcam & UI Components).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phases 0-5 are complete.

Your task is to port the Webcam helper and create React UI components that are DEFINITION-DRIVEN (auto-generated from definitions, like BlockDL's approach).

First, install Tailwind CSS and zustand:
```bash
npm install tailwindcss @tailwindcss/vite zustand
````

Set up Tailwind CSS v4 in the Vite config (add the tailwindcss plugin) and add `@import "tailwindcss"` to `src/index.css`.

Study the originals:

- `teachablemachine-community/libraries/image/src/utils/webcam.ts` (Webcam class with autobind)
- `blockdl/src/lib/layers/parameters.ts` (how BlockDL auto-generates forms from definitions)
- `blockdl/src/components/LayerNode.tsx` (how BlockDL renders definition-driven parameter UI)

Now create these files:

1. `src/features/teachable-image/input/webcam.ts`
   - Port the `Webcam` class from the original
   - REMOVE the `autobind-decorator` dependency entirely
   - Replace every `@autobind` decorated method with an arrow function class property:

     ```typescript
     // BEFORE (original):
     @autobind
     public play() { ... }

     // AFTER:
     public play = () => { ... }
     ```

   - Keep the same public API: constructor(width, height, flip), setup(), play(), pause(), stop(), update()
   - Fix error handling: use proper async/await instead of `.then(() => ..., () => reject)` pattern
   - Add proper TypeScript types (no `any`)
   - Import `cropTo` from `../preprocessing/crop`

2. `src/features/teachable-image/input/index.ts` — barrel export

3. `src/features/teachable-image/components/TrainingPanel.tsx`
   - Import `trainingDefinition` from definitions
   - Auto-generate form fields from `trainingDefinition.parameters`:
     - 'number' → number input with min/max from validation
     - 'select' → select dropdown with options
     - 'boolean' → checkbox
   - Display parameter labels and descriptions
   - Use controlled inputs with React state
   - Include a "Train" button that calls an `onTrain(params)` callback
   - Style with Tailwind CSS
   - This component should contain ZERO hardcoded parameter names — it's purely definition-driven

4. `src/features/teachable-image/components/PredictionView.tsx`
   - Props: `predictions: Prediction[]`
   - Renders a sorted list of predictions with:
     - Class name
     - Probability as percentage
     - Visual bar showing probability
   - Highlights the top prediction
   - Style with Tailwind CSS

5. `src/features/teachable-image/components/WebcamCapture.tsx`
   - React wrapper around the Webcam class
   - Shows live video preview
   - Provides a "Capture" button
   - Props: `onCapture(canvas: HTMLCanvasElement)`, `width`, `height`, `flip`
   - Uses useEffect for setup/cleanup, useRef for webcam instance
   - Style with Tailwind CSS

6. `src/features/teachable-image/components/index.ts` — barrel export

7. Update `src/features/teachable-image/facade/index.ts` — remove the Webcam TODO placeholder and export the real Webcam class

Now write tests:

8. `src/features/teachable-image/input/__tests__/webcam.test.ts`
   - Test: Webcam class has correct public methods (setup, play, pause, stop, update)
   - Test: constructor sets width, height, flip correctly
   - Test: default values (400, 400, false)

9. `src/features/teachable-image/components/__tests__/TrainingPanel.test.tsx`
   - Install `@testing-library/react` and `@testing-library/jest-dom` as dev deps
   - Test: renders all parameter fields from trainingDefinition.parameters
   - Test: no hardcoded parameter names in output (all come from definitions)
   - Test: input fields have correct min/max from validation
   - Test: onTrain callback receives parameter values

10. `src/features/teachable-image/components/__tests__/PredictionView.test.tsx`
    - Test: renders all predictions
    - Test: highlights top prediction
    - Test: shows probabilities as percentages

Run `npx vitest run` and ensure all tests pass.

```

---

## Phase 7 — State Management

> **Model**: Claude Sonnet 4

```

Read `plan.md` section §13 (Phase 7: State Management).

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. Phases 0-6 are complete.

Your task is to create a zustand store that manages the entire teachable-image pipeline state, following the same patterns as BlockDL's `flow-store.ts`.

Study BlockDL's store pattern:

- `blockdl/src/lib/flow-store.ts` (state interface, actions, debounced updates, history)

Now create:

1. `src/features/teachable-image/stores/pipeline-store.ts`
   - Use zustand `create()` with the following state shape:

   ```typescript
   interface PipelineState {
     // Configuration (from definitions)
     selectedBackbone: string;
     backboneParams: Record<string, unknown>;
     trainingParams: Record<string, unknown>;

     // Runtime state
     model: tf.LayersModel | null;
     truncatedModel: tf.Sequential | null;
     metadata: Metadata | null;
     isModelLoaded: boolean;
     isTraining: boolean;
     isTrained: boolean;
     trainingProgress: {
       epoch: number;
       totalEpochs: number;
       accuracy: number;
     } | null;

     // Sample state
     sampleCounts: number[];

     // Predictions
     lastPredictions: Prediction[] | null;

     // Actions
     setBackbone: (id: string) => void;
     setBackboneParams: (params: Record<string, unknown>) => void;
     setTrainingParams: (params: Record<string, unknown>) => void;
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

   - IMPORTANT: Do NOT store tf.Tensor objects directly in zustand state (causes React re-render issues). Store only serializable state. Keep tensor refs in module-level variables or refs.
   - Use the SampleStore from data/sample-store.ts internally (not exposed in state)
   - Actions delegate to engine functions:
     - `loadBackbone()` → reads selectedBackbone from state, gets definition, calls engine/backbone-loader
     - `train()` → sets isTraining=true, calls engine/trainer, sets isTraining=false, isTrained=true
     - `predict()` → calls engine/predictor, updates lastPredictions
     - `addExample()` → runs through truncated model, adds to sample store, updates sampleCounts
   - Training progress: use TFJS callbacks to update `trainingProgress` on each epoch
   - Initialize with defaults from definitions

2. `src/features/teachable-image/stores/index.ts` — barrel export

3. Now wire the store into the app. Update `src/App.tsx`:
   - Import the pipeline store
   - Import TrainingPanel, PredictionView, WebcamCapture components
   - Create a simple layout with:
     - Backbone selector (dropdown from backboneDefinitions keys)
     - Class label inputs (add/remove classes)
     - WebcamCapture component for collecting samples
     - Sample count display per class
     - TrainingPanel for training parameters + train button
     - PredictionView for showing results
   - Wire all components to the store actions
   - Style with Tailwind CSS

4. Update `src/features/teachable-image/index.ts` — add store export

Now write tests:

5. `src/features/teachable-image/stores/__tests__/pipeline-store.test.ts`
   - Test: initial state has null model, empty sampleCounts, isModelLoaded=false
   - Test: setBackbone updates selectedBackbone
   - Test: setTrainingParams updates trainingParams
   - Test: reset clears all state back to initial
   - Test: initial trainingParams match defaults from trainingDefinition
   - Test: initial selectedBackbone is 'mobilenet_v1' (or whichever is default)
   - Skip integration tests that require TFJS model loading (mark with .skip and TODO)

Run `npx vitest run` and ensure all tests pass.

Then run `npm run build` to verify the full project builds without TypeScript errors.
Then run `npm run lint` to verify no lint errors.

If there are any TypeScript or lint errors, fix them before finishing.

```

---

## Phase 8 — Final Integration & Cleanup

> **Model**: Claude Sonnet 4
> **This is a bonus phase** — run after all 7 phases are done.

```

You are working in `/home/adawolfs/projects/guategeeks-teachable-machine`. All 7 phases of the teachable-image implementation are complete.

Your task is final integration testing, cleanup, and documentation.

Do the following:

1. Run all tests: `npx vitest run`
   - Fix any failing tests
   - Count total tests passing

2. Run TypeScript check: `npx tsc --noEmit`
   - Fix any type errors

3. Run lint: `npm run lint`
   - Fix any lint errors

4. Run build: `npm run build`
   - Fix any build errors

5. Review the entire `src/features/teachable-image/` directory:
   - Ensure all barrel exports (index.ts files) are complete
   - Ensure no circular dependencies
   - Ensure all imports use `import type` for type-only imports
   - Ensure no `any` types remain (use `unknown` + type guards)
   - Ensure no `console.log` statements remain (use proper error handling)
   - Remove any `.skip` test markers that can now be resolved

6. Verify the facade API compatibility by checking that these imports would work:

   ```typescript
   import {
     CustomMobileNet,
     TeachableMobileNet,
     load,
     loadFromFiles,
     loadTruncatedMobileNet,
     createTeachable,
     Webcam,
     IMAGE_SIZE,
   } from "./features/teachable-image";
   ```

7. Create a summary in `docs/implementation-summary.md`:
   - List all files created with brief descriptions
   - List all dependencies added
   - List all tests and their status
   - List any known limitations or TODOs
   - Note the Phase 0 spike results (TFJS version used)

8. Update `plan.md` — add a "Completion Status" section at the top with:
   - Date completed
   - Total files created
   - Total tests passing
   - Any deviations from the original plan

Run all verification commands one final time:

```bash
npx vitest run && npx tsc --noEmit && npm run lint && npm run build
```

All four must pass before this phase is considered done.

```

---

## Troubleshooting Prompts

### If TFJS models fail to load (Phase 0)

```

The TFJS compatibility spike failed. The MobileNet models from Google Storage don't load with the latest @tensorflow/tfjs.

Error: [paste error here]

Try the following in order:

1. Pin to @tensorflow/tfjs@4.22.0 and re-run tests
2. If that fails, try @tensorflow/tfjs@3.21.0
3. If that fails, try @tensorflow/tfjs@1.3.1 (original pinned version) — but note this is very old
4. Document which version works in docs/spike-tfjs-results.md

Run `npx vitest run src/spike/tfjs-compat.test.ts` after each attempt.

```

### If Canvas/DOM tests fail in jsdom

```

Some tests are failing because jsdom doesn't fully support Canvas API.

For the failing tests:

1. Check if `@napi-rs/canvas` can be used as a jsdom Canvas polyfill
2. If not, mark the test with `.skip` and add comment: `// TODO: requires browser environment or canvas polyfill`
3. Ensure the skipped tests have clear descriptions of what they verify
4. Do NOT delete the tests — they should run when a proper canvas environment is available

```

### If TypeScript strict mode causes issues

```

There are TypeScript strict mode errors in the teachable-image feature.

Common fixes:

- Replace `any` with `unknown` and add type guards
- Add null checks before accessing optional properties
- Use `import type { ... }` for type-only imports (required by verbatimModuleSyntax)
- Add explicit return types to exported functions
- Replace `!` non-null assertions with proper null checks and error throws

Fix all errors. Run `npx tsc --noEmit` to verify.

```

---

## Quick Reference: Model Selection

| Situation | Use |
|-----------|-----|
| Normal phase implementation | Claude Sonnet 4 |
| TFJS compatibility debugging | o3 (OpenAI) |
| Complex architecture decisions | Claude Opus 4 |
| Simple config/boilerplate | GPT-4o |
| Test debugging | Claude Sonnet 4 |
| Performance optimization | Claude Opus 4 |
```
