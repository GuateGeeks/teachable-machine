/**
 * Phase 0: TFJS Compatibility Spike
 *
 * Verifies that modern TFJS (4.x) can:
 * 1. Load MobileNet v1/v2 from Google-hosted URLs
 * 2. Extract the correct truncation layers
 * 3. Build truncated models and run predictions
 * 4. Do all of the above without tensor memory leaks
 *
 * These are integration tests that require network access.
 * Run with: npx vitest run src/spike/tfjs-compat.test.ts
 */

import * as tf from "@tensorflow/tfjs";
import { describe, it, expect, afterAll, beforeAll } from "vitest";

// --- Constants (ported from original custom-mobilenet.ts) ---
const IMAGE_SIZE = 224;

const V1_ALPHA = 0.25;
const V1_CHECKPOINT_URL = `https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_${V1_ALPHA.toFixed(2)}_${IMAGE_SIZE}/model.json`;
const V1_TRAINING_LAYER = "conv_pw_13_relu";

const V2_ALPHA = 0.35;
const V2_CHECKPOINT_URL = `https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_${V2_ALPHA.toFixed(2)}_${IMAGE_SIZE}_no_top/model.json`;
const V2_TRAINING_LAYER = "out_relu";

// --- MobileNet V1 Tests ---
describe("MobileNet V1 Compatibility", () => {
  let mobilenetV1: tf.LayersModel;
  let truncatedV1: tf.Sequential;

  beforeAll(async () => {
    mobilenetV1 = await tf.loadLayersModel(V1_CHECKPOINT_URL);
  }, 120_000); // generous timeout for model download

  afterAll(() => {
    // Dispose only the truncated model if it exists (it shares layers with mobilenetV1).
    // Disposing both causes "already disposed" errors because layers are shared.
    if (truncatedV1) {
      truncatedV1.dispose();
    } else {
      mobilenetV1?.dispose();
    }
  });

  it("loads MobileNet v1 (alpha 0.25) from Google Storage", () => {
    expect(mobilenetV1).toBeDefined();
    expect(mobilenetV1.inputs.length).toBeGreaterThan(0);
  });

  it("has the expected truncation layer: conv_pw_13_relu", () => {
    const layer = mobilenetV1.getLayer(V1_TRAINING_LAYER);
    expect(layer).toBeDefined();
    expect(layer.name).toBe(V1_TRAINING_LAYER);
  });

  it("builds a truncated model with Flatten and predicts on dummy input", async () => {
    const layer = mobilenetV1.getLayer(V1_TRAINING_LAYER);
    const truncatedBase = tf.model({
      inputs: mobilenetV1.inputs,
      outputs: layer.output,
    });

    truncatedV1 = tf.sequential();
    truncatedV1.add(truncatedBase);
    truncatedV1.add(tf.layers.flatten());

    const tensorsBefore = tf.memory().numTensors;

    const dummyInput = tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3]);
    const prediction = truncatedV1.predict(dummyInput) as tf.Tensor;

    expect(prediction.shape.length).toBe(2); // [batch, features]
    expect(prediction.shape[0]).toBe(1);
    expect(prediction.shape[1]).toBeGreaterThan(0);

    // Log feature dimension for documentation
    console.log(`  V1 truncated output shape: [${prediction.shape}]`);

    prediction.dispose();
    dummyInput.dispose();

    const tensorsAfter = tf.memory().numTensors;
    expect(tensorsAfter).toBe(tensorsBefore);
  });
});

// --- MobileNet V2 Tests ---
describe("MobileNet V2 Compatibility", () => {
  let mobilenetV2: tf.LayersModel;
  let truncatedV2: tf.Sequential;

  beforeAll(async () => {
    mobilenetV2 = await tf.loadLayersModel(V2_CHECKPOINT_URL);
  }, 120_000);

  afterAll(() => {
    // Dispose only the truncated model if it exists (it shares layers with mobilenetV2).
    // Disposing both causes "already disposed" errors because layers are shared.
    if (truncatedV2) {
      truncatedV2.dispose();
    } else {
      mobilenetV2?.dispose();
    }
  });

  it("loads MobileNet v2 (alpha 0.35) from Google Storage", () => {
    expect(mobilenetV2).toBeDefined();
    expect(mobilenetV2.inputs.length).toBeGreaterThan(0);
  });

  it("has the expected truncation layer: out_relu", () => {
    const layer = mobilenetV2.getLayer(V2_TRAINING_LAYER);
    expect(layer).toBeDefined();
    expect(layer.name).toBe(V2_TRAINING_LAYER);
  });

  it("builds a truncated model with GlobalAveragePooling2D and predicts on dummy input", async () => {
    const layer = mobilenetV2.getLayer(V2_TRAINING_LAYER);
    const truncatedBase = tf.model({
      inputs: mobilenetV2.inputs,
      outputs: layer.output,
    });

    truncatedV2 = tf.sequential();
    truncatedV2.add(truncatedBase);
    truncatedV2.add(tf.layers.globalAveragePooling2d({}));

    const tensorsBefore = tf.memory().numTensors;

    const dummyInput = tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3]);
    const prediction = truncatedV2.predict(dummyInput) as tf.Tensor;

    expect(prediction.shape.length).toBe(2); // [batch, features]
    expect(prediction.shape[0]).toBe(1);
    expect(prediction.shape[1]).toBeGreaterThan(0);

    // Log feature dimension for documentation
    console.log(`  V2 truncated output shape: [${prediction.shape}]`);

    prediction.dispose();
    dummyInput.dispose();

    const tensorsAfter = tf.memory().numTensors;
    expect(tensorsAfter).toBe(tensorsBefore);
  });
});

// --- URL Construction Tests (no network needed) ---
describe("URL Construction", () => {
  it("builds correct v1 URLs for all valid alphas", () => {
    const validAlphas = [0.25, 0.5, 0.75, 1.0];
    const expectedUrls = [
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json",
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.50_224/model.json",
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.75_224/model.json",
      // Note: 1.00 → 1.0 edge case from original code
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json",
    ];

    validAlphas.forEach((alpha, i) => {
      let alphaString = alpha.toFixed(2);
      if (alphaString === "1.00") alphaString = "1.0";
      const url = `https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_${alphaString}_${IMAGE_SIZE}/model.json`;
      expect(url).toBe(expectedUrls[i]);
    });
  });

  it("builds correct v2 URLs for all valid alphas", () => {
    const validAlphas = [0.35, 0.5, 0.75, 1.0];
    const expectedUrls = [
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.50_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.75_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.00_224_no_top/model.json",
    ];

    validAlphas.forEach((alpha, i) => {
      const url = `https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_${alpha.toFixed(2)}_${IMAGE_SIZE}_no_top/model.json`;
      expect(url).toBe(expectedUrls[i]);
    });
  });
});
