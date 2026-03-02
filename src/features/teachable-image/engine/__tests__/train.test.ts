import { describe, it, expect } from "vitest";
import { createTrainingDatasets } from "../train";

describe("createTrainingDatasets", () => {
  it("throws when any class has no examples", () => {
    const examples: Float32Array[][] = [[], [new Float32Array([1, 2, 3])]];
    expect(() => createTrainingDatasets(examples, 2, 0.15)).toThrow(
      "Add some examples before training",
    );
  });

  it("returns train and validation datasets", () => {
    const examples: Float32Array[][] = [
      [new Float32Array([1, 2]), new Float32Array([3, 4])],
      [new Float32Array([5, 6]), new Float32Array([7, 8])],
    ];

    const { trainDataset, validationDataset } = createTrainingDatasets(
      examples,
      2,
      0.5,
    );

    expect(trainDataset).toBeDefined();
    expect(validationDataset).toBeDefined();
  });
});
