import { describe, it, expect } from "vitest";
import {
  headLayerDefinitions,
  getHeadLayerDefinition,
  getHeadLayerTypes,
  getHeadLayersByCategory,
  ACTIVATION_OPTIONS,
} from "../head-layer-definitions";

describe("headLayerDefinitions", () => {
  const expectedTypes = [
    "Dense",
    "Dropout",
    "BatchNormalization",
    "Activation",
    "Flatten",
  ];

  it("contains all 5 expected layer types", () => {
    const types = getHeadLayerTypes();
    for (const expected of expectedTypes) {
      expect(types).toContain(expected);
    }
    expect(types).toHaveLength(5);
  });

  it("getHeadLayerDefinition returns definition for valid type", () => {
    const dense = getHeadLayerDefinition("Dense");
    expect(dense).toBeDefined();
    expect(dense!.metadata.icon).toBe("🔗");
  });

  it("getHeadLayerDefinition returns undefined for unknown type", () => {
    expect(getHeadLayerDefinition("Conv2D")).toBeUndefined();
  });

  it("getHeadLayersByCategory returns correct layers for core", () => {
    const coreLayers = getHeadLayersByCategory("core");
    const coreTypes = coreLayers.map((l) => l.type);
    expect(coreTypes).toContain("Dense");
    expect(coreTypes).toContain("Activation");
  });

  it("getHeadLayersByCategory returns correct layers for regularization", () => {
    const regLayers = getHeadLayersByCategory("regularization");
    const regTypes = regLayers.map((l) => l.type);
    expect(regTypes).toContain("Dropout");
    expect(regTypes).toContain("BatchNormalization");
  });

  describe("all layers have valid defaults", () => {
    for (const [type, def] of Object.entries(headLayerDefinitions)) {
      it(`${type} parameters all have defaults`, () => {
        for (const param of def.parameters) {
          expect(param.default).toBeDefined();
        }
      });
    }
  });

  describe("all select parameters have non-empty options", () => {
    for (const [type, def] of Object.entries(headLayerDefinitions)) {
      for (const param of def.parameters) {
        if (param.type === "select") {
          it(`${type}.${param.key} has options`, () => {
            expect(param.options).toBeDefined();
            expect(param.options!.length).toBeGreaterThan(0);
            for (const opt of param.options!) {
              expect(opt.value).toBeTruthy();
              expect(opt.label).toBeTruthy();
            }
          });
        }
      }
    }
  });

  it("ACTIVATION_OPTIONS contains standard activations", () => {
    const values = ACTIVATION_OPTIONS.map((o) => o.value);
    expect(values).toContain("relu");
    expect(values).toContain("sigmoid");
    expect(values).toContain("tanh");
    expect(values).toContain("softmax");
    expect(values).toContain("linear");
  });
});

describe("Dense", () => {
  const dense = headLayerDefinitions.Dense;

  describe("computeShape", () => {
    it("returns [units] for 1D input", () => {
      expect(dense.computeShape([1280], { units: 256 })).toEqual([256]);
    });

    it("returns [units] for 2D input", () => {
      expect(dense.computeShape([10, 128], { units: 64 })).toEqual([64]);
    });

    it("returns null for 3D+ input", () => {
      expect(dense.computeShape([7, 7, 512], { units: 128 })).toBeNull();
    });

    it("defaults to 128 units when param missing", () => {
      expect(dense.computeShape([1280], {})).toEqual([128]);
    });
  });

  describe("validateInputs", () => {
    it("accepts 1D input", () => {
      expect(dense.validateInputs([128], {}).isValid).toBe(true);
    });

    it("accepts 2D input", () => {
      expect(dense.validateInputs([10, 128], {}).isValid).toBe(true);
    });

    it("rejects empty input", () => {
      const result = dense.validateInputs([], {});
      expect(result.isValid).toBe(false);
      expect(result.errorMessage).toBeDefined();
    });

    it("rejects 3D+ input", () => {
      const result = dense.validateInputs([7, 7, 512], {});
      expect(result.isValid).toBe(false);
      expect(result.errorMessage).toContain("Flatten");
    });
  });
});

describe("Dropout", () => {
  const dropout = headLayerDefinitions.Dropout;

  describe("computeShape", () => {
    it("passes through input shape unchanged", () => {
      expect(dropout.computeShape([128], { rate: 0.5 })).toEqual([128]);
    });

    it("passes through multi-dimensional input", () => {
      expect(dropout.computeShape([7, 7, 512], { rate: 0.3 })).toEqual([
        7, 7, 512,
      ]);
    });
  });

  describe("validateInputs", () => {
    it("accepts any input shape", () => {
      expect(dropout.validateInputs([128], {}).isValid).toBe(true);
      expect(dropout.validateInputs([7, 7, 512], {}).isValid).toBe(true);
    });
  });
});

describe("BatchNormalization", () => {
  const batchNorm = headLayerDefinitions.BatchNormalization;

  describe("computeShape", () => {
    it("passes through 1D input shape unchanged", () => {
      expect(batchNorm.computeShape([128], {})).toEqual([128]);
    });

    it("passes through multi-dimensional input unchanged", () => {
      expect(batchNorm.computeShape([7, 7, 512], {})).toEqual([7, 7, 512]);
    });
  });

  describe("validateInputs", () => {
    it("accepts 1D input", () => {
      expect(batchNorm.validateInputs([128], {}).isValid).toBe(true);
    });

    it("rejects empty input", () => {
      const result = batchNorm.validateInputs([], {});
      expect(result.isValid).toBe(false);
    });
  });
});

describe("Activation", () => {
  const activation = headLayerDefinitions.Activation;

  describe("computeShape", () => {
    it("passes through input shape unchanged", () => {
      expect(
        activation.computeShape([128], { activation_function: "relu" }),
      ).toEqual([128]);
    });
  });

  describe("validateInputs", () => {
    it("accepts any input shape", () => {
      expect(activation.validateInputs([128], {}).isValid).toBe(true);
    });
  });
});

describe("Flatten", () => {
  const flatten = headLayerDefinitions.Flatten;

  describe("computeShape", () => {
    it("multiplies all dimensions into a single value", () => {
      expect(flatten.computeShape([7, 7, 512], {})).toEqual([25088]);
    });

    it("passes through 1D input (product = same value)", () => {
      expect(flatten.computeShape([1280], {})).toEqual([1280]);
    });

    it("handles 2D input", () => {
      expect(flatten.computeShape([10, 128], {})).toEqual([1280]);
    });
  });

  describe("validateInputs", () => {
    it("accepts any input shape", () => {
      expect(flatten.validateInputs([7, 7, 512], {}).isValid).toBe(true);
    });
  });
});
