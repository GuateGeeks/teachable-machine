import { describe, it, expect } from "vitest";
import {
  backboneDefinitions,
  getBackboneDefinition,
} from "../backbone-definitions";

describe("backboneDefinitions", () => {
  it("includes mobilenet_v1 and mobilenet_v2", () => {
    expect(backboneDefinitions.mobilenet_v1).toBeDefined();
    expect(backboneDefinitions.mobilenet_v2).toBeDefined();
  });

  it("resolves correct v1 checkpoint URLs", () => {
    const v1 = backboneDefinitions.mobilenet_v1;
    const urls = [0.25, 0.5, 0.75, 1.0].map((alpha) =>
      v1.resolveCheckpointUrl(alpha),
    );

    expect(urls).toEqual([
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json",
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.50_224/model.json",
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.75_224/model.json",
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json",
    ]);
  });

  it("resolves correct v2 checkpoint URLs", () => {
    const v2 = backboneDefinitions.mobilenet_v2;
    const urls = [0.35, 0.5, 0.75, 1.0].map((alpha) =>
      v2.resolveCheckpointUrl(alpha),
    );

    expect(urls).toEqual([
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.50_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.75_224_no_top/model.json",
      "https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.00_224_no_top/model.json",
    ]);
  });

  it("uses expected training layers and post-truncation", () => {
    const v1 = backboneDefinitions.mobilenet_v1;
    const v2 = backboneDefinitions.mobilenet_v2;

    expect(v1.trainingLayerName).toBe("conv_pw_13_relu");
    expect(v1.postTruncation).toBe("flatten");

    expect(v2.trainingLayerName).toBe("out_relu");
    expect(v2.postTruncation).toBe("globalAveragePooling2d");
  });

  it("has valid defaults and alpha options", () => {
    const v1 = backboneDefinitions.mobilenet_v1;
    const v2 = backboneDefinitions.mobilenet_v2;

    const v1Alpha = v1.parameters.find((param) => param.key === "alpha");
    const v2Alpha = v2.parameters.find((param) => param.key === "alpha");

    expect(v1Alpha?.default).toBe("0.25");
    expect(v2Alpha?.default).toBe("0.35");

    const v1Options = v1Alpha?.options ?? [];
    const v2Options = v2Alpha?.options ?? [];

    expect(v1Options.length).toBeGreaterThan(0);
    expect(v2Options.length).toBeGreaterThan(0);

    v1Options.forEach((option) => {
      expect(option.value.length).toBeGreaterThan(0);
      expect(option.label.length).toBeGreaterThan(0);
    });

    v2Options.forEach((option) => {
      expect(option.value.length).toBeGreaterThan(0);
      expect(option.label.length).toBeGreaterThan(0);
    });
  });

  it("returns undefined for unknown backbone ids", () => {
    expect(getBackboneDefinition("unknown")).toBeUndefined();
  });
});
