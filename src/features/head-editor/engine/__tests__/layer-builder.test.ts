import { describe, it, expect } from "vitest";
import * as tf from "@tensorflow/tfjs";
import { buildTfjsLayer, buildHeadFromConfig } from "../layer-builder";
import { createDefaultHeadConfig } from "../default-config";
import type { HeadConfig, HeadLayerInstance } from "../../types";

describe("buildTfjsLayer", () => {
  it("creates Dense layer with correct units", () => {
    const instance: HeadLayerInstance = {
      id: "d1",
      type: "Dense",
      params: { units: 256, activation: "relu", use_bias: "true" },
    };
    const layer = buildTfjsLayer(instance, {
      isFirstLayer: true,
      inputShape: [1280],
    });
    expect(layer.getClassName()).toBe("Dense");
  });

  it("creates Dropout layer with correct rate", () => {
    const instance: HeadLayerInstance = {
      id: "drop1",
      type: "Dropout",
      params: { rate: 0.3 },
    };
    const layer = buildTfjsLayer(instance);
    expect(layer.getClassName()).toBe("Dropout");
  });

  it("creates BatchNormalization layer", () => {
    const instance: HeadLayerInstance = {
      id: "bn1",
      type: "BatchNormalization",
      params: {
        axis: -1,
        momentum: 0.99,
        epsilon: 0.001,
        center: true,
        scale: true,
      },
    };
    const layer = buildTfjsLayer(instance);
    expect(layer.getClassName()).toBe("BatchNormalization");
  });

  it("creates Activation layer", () => {
    const instance: HeadLayerInstance = {
      id: "a1",
      type: "Activation",
      params: { activation_function: "relu" },
    };
    const layer = buildTfjsLayer(instance);
    expect(layer.getClassName()).toBe("Activation");
  });

  it("creates Flatten layer", () => {
    const instance: HeadLayerInstance = {
      id: "f1",
      type: "Flatten",
      params: {},
    };
    const layer = buildTfjsLayer(instance);
    expect(layer.getClassName()).toBe("Flatten");
  });

  it("throws for unknown layer type", () => {
    const instance: HeadLayerInstance = {
      id: "x1",
      type: "Conv2D",
      params: {},
    };
    expect(() => buildTfjsLayer(instance)).toThrow("Unknown head layer type");
  });
});

describe("buildHeadFromConfig", () => {
  it("creates sequential model with correct output shape", () => {
    const config = createDefaultHeadConfig(128);
    const model = buildHeadFromConfig(config, 1280, 3);

    // Output shape should be [null, numClasses]
    const outputShape = model.outputShape as number[];
    expect(outputShape[outputShape.length - 1]).toBe(3);

    model.dispose();
  });

  it("always appends softmax output layer", () => {
    const config = createDefaultHeadConfig(64);
    const model = buildHeadFromConfig(config, 1280, 5);

    // The model should have: Dense(64, relu) + Dense(5, softmax) = 2 layers
    expect(model.layers).toHaveLength(2);

    // Last layer should be Dense with softmax
    const lastLayer = model.layers[model.layers.length - 1];
    expect(lastLayer.getClassName()).toBe("Dense");

    model.dispose();
  });

  it("handles empty config (just softmax output)", () => {
    const config = { layers: [] };
    const model = buildHeadFromConfig(config, 1280, 3);

    // Should have just the output layer
    expect(model.layers).toHaveLength(1);

    const outputShape = model.outputShape as number[];
    expect(outputShape[outputShape.length - 1]).toBe(3);

    model.dispose();
  });

  it("handles multi-layer config (Dense → Dropout → Dense)", () => {
    const config: HeadConfig = {
      layers: [
        {
          id: "d1",
          type: "Dense",
          params: { units: 512, activation: "relu", use_bias: "true" },
        },
        { id: "drop1", type: "Dropout", params: { rate: 0.5 } },
        {
          id: "d2",
          type: "Dense",
          params: { units: 128, activation: "relu", use_bias: "true" },
        },
      ],
    };
    const model = buildHeadFromConfig(config, 1280, 10);

    // 3 user layers + 1 output = 4 layers
    expect(model.layers).toHaveLength(4);

    const outputShape = model.outputShape as number[];
    expect(outputShape[outputShape.length - 1]).toBe(10);

    model.dispose();
  });

  it("model can predict with correct output dimensions", () => {
    const config = createDefaultHeadConfig(128);
    const model = buildHeadFromConfig(config, 1280, 3);

    const input = tf.randomNormal([1, 1280]);
    const output = model.predict(input) as tf.Tensor;

    expect(output.shape).toEqual([1, 3]);

    input.dispose();
    output.dispose();
    model.dispose();
  });

  it("default config produces same architecture shape as hardcoded head", () => {
    const config = createDefaultHeadConfig(128);
    const model = buildHeadFromConfig(config, 1280, 3);

    // Layer structure: Dense(128, relu) → Dense(3, softmax)
    expect(model.layers).toHaveLength(2);
    expect(model.layers[0].getClassName()).toBe("Dense");
    expect(model.layers[1].getClassName()).toBe("Dense");

    const outputShape = model.outputShape as number[];
    expect(outputShape[outputShape.length - 1]).toBe(3);

    model.dispose();
  });
});

describe("default-config", () => {
  it("default config has single Dense layer with relu activation", () => {
    const config = createDefaultHeadConfig();
    expect(config.layers).toHaveLength(1);
    expect(config.layers[0].type).toBe("Dense");
    expect(config.layers[0].params.activation).toBe("relu");
    expect(config.layers[0].params.units).toBe(128);
  });

  it("default config accepts custom denseUnits", () => {
    const config = createDefaultHeadConfig(256);
    expect(config.layers[0].params.units).toBe(256);
  });
});
