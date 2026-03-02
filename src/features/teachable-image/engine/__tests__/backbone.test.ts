import { describe, it, expect } from "vitest";
import { resolveBackboneConfig } from "../backbone";

describe("resolveBackboneConfig", () => {
  it("defaults to MobileNet v1 with default alpha", () => {
    const resolved = resolveBackboneConfig();
    expect(resolved.backboneId).toBe("mobilenet_v1");
    expect(resolved.alpha).toBe(0.25);
    expect(resolved.trainingLayer).toBe("conv_pw_13_relu");
  });

  it("resolves v2 configuration with custom alpha", () => {
    const resolved = resolveBackboneConfig({ version: 2, alpha: 0.75 });
    expect(resolved.backboneId).toBe("mobilenet_v2");
    expect(resolved.alpha).toBe(0.75);
    expect(resolved.trainingLayer).toBe("out_relu");
  });

  it("accepts explicit checkpointUrl and trainingLayer", () => {
    const resolved = resolveBackboneConfig({
      version: 1,
      checkpointUrl: "https://example.com/model.json",
      trainingLayer: "custom_layer",
    });
    expect(resolved.checkpointUrl).toBe("https://example.com/model.json");
    expect(resolved.trainingLayer).toBe("custom_layer");
  });
});
