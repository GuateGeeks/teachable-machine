import { describe, it, expect } from "vitest";
import { fillMetadata } from "../metadata";

describe("fillMetadata", () => {
  it("applies default values", () => {
    const metadata = fillMetadata({ labels: ["a"] });

    expect(metadata.packageName).toBe("@teachablemachine/image");
    expect(metadata.packageVersion).toBe("0.0.0");
    expect(metadata.labels).toEqual(["a"]);
    expect(metadata.modelName).toBe("untitled");
    expect(metadata.imageSize).toBe(224);
  });
});
