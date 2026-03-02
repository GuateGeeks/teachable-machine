import { describe, it, expect } from "vitest";
import {
  getDefaultParams,
  validateParameterValues,
  shouldShowParameter,
  getVisibleParameters,
} from "../parameters";
import type { ParameterDefinition } from "../../types";

describe("getDefaultParams", () => {
  it("returns correct defaults for Dense", () => {
    const defaults = getDefaultParams("Dense");
    expect(defaults.units).toBe(128);
    expect(defaults.activation).toBe("relu");
    expect(defaults.use_bias).toBe("true");
  });

  it("returns correct defaults for Dropout", () => {
    const defaults = getDefaultParams("Dropout");
    expect(defaults.rate).toBe(0.5);
  });

  it("returns correct defaults for BatchNormalization", () => {
    const defaults = getDefaultParams("BatchNormalization");
    expect(defaults.axis).toBe(-1);
    expect(defaults.momentum).toBe(0.99);
    expect(defaults.epsilon).toBe(0.001);
    expect(defaults.center).toBe(true);
    expect(defaults.scale).toBe(true);
  });

  it("returns correct defaults for Activation", () => {
    const defaults = getDefaultParams("Activation");
    expect(defaults.activation_function).toBe("relu");
  });

  it("returns empty record for Flatten (no params)", () => {
    const defaults = getDefaultParams("Flatten");
    expect(Object.keys(defaults)).toHaveLength(0);
  });

  it("returns empty record for unknown layer type", () => {
    const defaults = getDefaultParams("NonExistent");
    expect(Object.keys(defaults)).toHaveLength(0);
  });
});

describe("validateParameterValues", () => {
  it("passes valid Dense params", () => {
    const result = validateParameterValues("Dense", {
      units: 256,
      activation: "relu",
      use_bias: "true",
    });
    expect(result.isValid).toBe(true);
    expect(result.errors).toHaveLength(0);
  });

  it("catches Dense units below minimum", () => {
    const result = validateParameterValues("Dense", {
      units: 0,
      activation: "relu",
    });
    expect(result.isValid).toBe(false);
    expect(result.errors.some((e) => e.includes("at least"))).toBe(true);
  });

  it("catches Dense units above maximum", () => {
    const result = validateParameterValues("Dense", {
      units: 99999,
      activation: "relu",
    });
    expect(result.isValid).toBe(false);
    expect(result.errors.some((e) => e.includes("at most"))).toBe(true);
  });

  it("catches invalid select value", () => {
    const result = validateParameterValues("Dense", {
      units: 128,
      activation: "nonexistent_activation",
    });
    expect(result.isValid).toBe(false);
    expect(result.errors.some((e) => e.includes("must be one of"))).toBe(true);
  });

  it("catches Dropout rate out of range", () => {
    const result = validateParameterValues("Dropout", { rate: 1.5 });
    expect(result.isValid).toBe(false);
  });

  it("passes valid Dropout params", () => {
    const result = validateParameterValues("Dropout", { rate: 0.3 });
    expect(result.isValid).toBe(true);
  });

  it("returns error for unknown layer type", () => {
    const result = validateParameterValues("Unknown", {});
    expect(result.isValid).toBe(false);
    expect(result.errors[0]).toContain("Unknown layer type");
  });

  it("passes Flatten with no params", () => {
    const result = validateParameterValues("Flatten", {});
    expect(result.isValid).toBe(true);
  });

  it("catches NaN number values", () => {
    const result = validateParameterValues("Dense", {
      units: "not_a_number",
    });
    expect(result.isValid).toBe(false);
    expect(result.errors.some((e) => e.includes("must be a number"))).toBe(
      true,
    );
  });
});

describe("shouldShowParameter", () => {
  it("returns true for parameter with no conditional", () => {
    const param: ParameterDefinition = {
      key: "units",
      type: "number",
      label: "Units",
      default: 128,
    };
    expect(shouldShowParameter(param, {})).toBe(true);
  });

  it("returns true when showWhen condition is met (string match)", () => {
    const param: ParameterDefinition = {
      key: "kernel_size",
      type: "number",
      label: "Kernel Size",
      default: 3,
      conditional: { showWhen: { type: "image" } },
    };
    expect(shouldShowParameter(param, { type: "image" })).toBe(true);
  });

  it("returns false when showWhen condition is not met", () => {
    const param: ParameterDefinition = {
      key: "kernel_size",
      type: "number",
      label: "Kernel Size",
      default: 3,
      conditional: { showWhen: { type: "image" } },
    };
    expect(shouldShowParameter(param, { type: "text" })).toBe(false);
  });

  it("returns true when showWhen array condition is met", () => {
    const param: ParameterDefinition = {
      key: "units",
      type: "number",
      label: "Units",
      default: 128,
      conditional: { showWhen: { mode: ["train", "eval"] } },
    };
    expect(shouldShowParameter(param, { mode: "train" })).toBe(true);
  });

  it("returns false when showWhen array condition is not met", () => {
    const param: ParameterDefinition = {
      key: "units",
      type: "number",
      label: "Units",
      default: 128,
      conditional: { showWhen: { mode: ["train", "eval"] } },
    };
    expect(shouldShowParameter(param, { mode: "test" })).toBe(false);
  });
});

describe("getVisibleParameters", () => {
  it("returns all parameters when no conditions exist", () => {
    const params = getVisibleParameters("Dense", {
      units: 128,
      activation: "relu",
      use_bias: "true",
    });
    expect(params).toHaveLength(3);
  });

  it("returns empty array for unknown layer type", () => {
    const params = getVisibleParameters("Unknown", {});
    expect(params).toHaveLength(0);
  });

  it("returns empty array for layer with no parameters", () => {
    const params = getVisibleParameters("Flatten", {});
    expect(params).toHaveLength(0);
  });
});
