import { describe, it, expect } from "vitest";
import * as tf from "@tensorflow/tfjs";
import { getTopKClasses } from "../predict";

describe("getTopKClasses", () => {
  it("returns the top-K predictions", async () => {
    const labels = ["a", "b", "c", "d"];
    const logits = tf.tensor1d([0.1, 0.9, 0.4, 0.2]);

    const results = await getTopKClasses(labels, logits, 2);

    expect(results[0].className).toBe("b");
    expect(results[0].probability).toBeCloseTo(0.9, 5);
    expect(results[1].className).toBe("c");
    expect(results[1].probability).toBeCloseTo(0.4, 5);

    logits.dispose();
  });
});
