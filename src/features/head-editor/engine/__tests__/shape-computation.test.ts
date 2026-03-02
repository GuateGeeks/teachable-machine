import { describe, it, expect } from "vitest";
import { computeHeadShapes } from "../shape-computation";
import type { HeadLayerInstance } from "../../types";

describe("computeHeadShapes", () => {
  it("computes shape for a single Dense layer", () => {
    const layers: HeadLayerInstance[] = [
      { id: "d1", type: "Dense", params: { units: 256, activation: "relu" } },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(true);
    expect(result.shapes).toHaveLength(1);
    expect(result.shapes[0].outputShape).toEqual([256]);
  });

  it("propagates through Dense → Dropout chain", () => {
    const layers: HeadLayerInstance[] = [
      { id: "d1", type: "Dense", params: { units: 256, activation: "relu" } },
      { id: "drop1", type: "Dropout", params: { rate: 0.5 } },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(true);
    expect(result.shapes[0].outputShape).toEqual([256]);
    expect(result.shapes[1].outputShape).toEqual([256]);
  });

  it("propagates through Dense → BatchNorm → Dense chain", () => {
    const layers: HeadLayerInstance[] = [
      { id: "d1", type: "Dense", params: { units: 512, activation: "relu" } },
      {
        id: "bn1",
        type: "BatchNormalization",
        params: { axis: -1, momentum: 0.99, epsilon: 0.001 },
      },
      { id: "d2", type: "Dense", params: { units: 128, activation: "relu" } },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(true);
    expect(result.shapes[0].outputShape).toEqual([512]);
    expect(result.shapes[1].outputShape).toEqual([512]);
    expect(result.shapes[2].outputShape).toEqual([128]);
  });

  it("Flatten reduces multi-dimensional input", () => {
    const layers: HeadLayerInstance[] = [
      { id: "f1", type: "Flatten", params: {} },
      { id: "d1", type: "Dense", params: { units: 64 } },
    ];
    const result = computeHeadShapes(layers, [7, 7, 512]);
    expect(result.isValid).toBe(true);
    expect(result.shapes[0].outputShape).toEqual([25088]);
    expect(result.shapes[1].outputShape).toEqual([64]);
  });

  it("reports error for Dense with 3D input (needs Flatten first)", () => {
    const layers: HeadLayerInstance[] = [
      { id: "d1", type: "Dense", params: { units: 128 } },
    ];
    const result = computeHeadShapes(layers, [7, 7, 512]);
    expect(result.isValid).toBe(false);
    expect(result.shapes[0].error).toContain("Flatten");
  });

  it("handles empty layers list", () => {
    const result = computeHeadShapes([], [1280]);
    expect(result.isValid).toBe(true);
    expect(result.shapes).toHaveLength(0);
  });

  it("reports error for unknown layer type", () => {
    const layers: HeadLayerInstance[] = [
      { id: "x1", type: "Conv2D", params: {} },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(false);
    expect(result.shapes[0].error).toContain("Unknown");
  });

  it("continues after error to report all issues", () => {
    const layers: HeadLayerInstance[] = [
      { id: "x1", type: "Unknown", params: {} },
      { id: "d1", type: "Dense", params: { units: 128 } },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(false);
    expect(result.shapes).toHaveLength(2);
    expect(result.shapes[0].error).toBeDefined();
    // Dense still gets the original backbone shape since unknown failed
    // (but it receives the shape from before the unknown layer)
  });

  it("propagates through Activation layer", () => {
    const layers: HeadLayerInstance[] = [
      { id: "d1", type: "Dense", params: { units: 64, activation: "linear" } },
      { id: "a1", type: "Activation", params: { activation_function: "relu" } },
    ];
    const result = computeHeadShapes(layers, [1280]);
    expect(result.isValid).toBe(true);
    expect(result.shapes[1].outputShape).toEqual([64]);
  });
});
