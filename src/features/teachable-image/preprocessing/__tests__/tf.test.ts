import { describe, it, expect } from "vitest";
import * as tf from "@tensorflow/tfjs";
import { cropTensor, normalizeImage } from "../tf";

describe("preprocessing tf utilities", () => {
  it("crops to a centered square", async () => {
    const image = tf.zeros([8, 4, 3]) as tf.Tensor3D;
    const cropped = cropTensor(image);

    expect(cropped.shape).toEqual([4, 4, 3]);

    image.dispose();
    cropped.dispose();
  });

  it("normalizes to the expected range", async () => {
    const normalization = { divisor: 127, offset: 1 };
    const image = tf.fill([1, 2, 2, 3], 127) as tf.Tensor4D;
    const normalized = normalizeImage(image, normalization);
    const values = await normalized.data();

    expect(values.every((value) => value === 0)).toBe(true);

    image.dispose();
    normalized.dispose();
  });
});
