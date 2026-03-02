import { describe, it, expect } from "vitest";
import { trainingDefinition } from "../training-definitions";

describe("trainingDefinition", () => {
  it("includes all required parameters", () => {
    const keys = trainingDefinition.parameters.map((param) => param.key);
    expect(keys).toEqual(["epochs", "batchSize", "learningRate", "denseUnits"]);
  });

  it("sets sensible defaults", () => {
    const defaults = Object.fromEntries(
      trainingDefinition.parameters.map((param) => [param.key, param.default]),
    );

    expect(defaults.epochs).toBe(50);
    expect(defaults.batchSize).toBe(16);
    expect(defaults.learningRate).toBe(0.001);
    expect(defaults.denseUnits).toBe(100);
  });

  it("defines reasonable validation ranges", () => {
    const byKey = Object.fromEntries(
      trainingDefinition.parameters.map((param) => [param.key, param]),
    );

    expect(byKey.epochs.validation?.min).toBe(1);
    expect(byKey.batchSize.validation?.min).toBe(1);
    expect(byKey.learningRate.validation?.min).toBeGreaterThan(0);
    expect(byKey.denseUnits.validation?.min).toBe(1);

    expect(byKey.epochs.validation?.max).toBeGreaterThan(50);
    expect(byKey.batchSize.validation?.max).toBeGreaterThan(16);
    expect(byKey.learningRate.validation?.max).toBeGreaterThan(0.001);
    expect(byKey.denseUnits.validation?.max).toBeGreaterThan(100);
  });

  it("uses the expected validation fraction", () => {
    expect(trainingDefinition.validationFraction).toBe(0.15);
  });

  it("uses the two-layer dense head architecture", () => {
    expect(trainingDefinition.headArchitecture).toBe("two_layer_dense");
  });
});
