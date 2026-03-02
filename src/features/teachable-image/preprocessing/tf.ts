import * as tf from "@tensorflow/tfjs";
import type { PreprocessingDefinition } from "../types";

type RasterElement =
  | HTMLImageElement
  | HTMLVideoElement
  | HTMLCanvasElement
  | ImageBitmap;

const toNormalizationScalar = (value: number) => tf.scalar(value);

export const normalizeImage = (
  image: tf.Tensor4D,
  normalization: PreprocessingDefinition["normalization"],
) => {
  const divisor = toNormalizationScalar(normalization.divisor);
  const offset = toNormalizationScalar(normalization.offset);
  return image.toFloat().div(divisor).sub(offset);
};

export const cropTensor = (
  image: tf.Tensor3D,
  grayscaleModel?: boolean,
  grayscaleInput?: boolean,
): tf.Tensor3D => {
  const size = Math.min(image.shape[0], image.shape[1]);
  const centerHeight = image.shape[0] / 2;
  const beginHeight = centerHeight - size / 2;
  const centerWidth = image.shape[1] / 2;
  const beginWidth = centerWidth - size / 2;

  if (grayscaleModel && !grayscaleInput) {
    let grayscale = image.slice([beginHeight, beginWidth, 0], [size, size, 3]);
    grayscale = grayscale.reshape([size * size, 1, 3]);
    const rgbWeights = tf.tensor1d([0.2989, 0.587, 0.114]);
    grayscale = tf.mul(grayscale, rgbWeights);
    grayscale = grayscale.reshape([size, size, 3]);
    grayscale = tf.sum(grayscale, -1);
    grayscale = tf.expandDims(grayscale, -1);
    return grayscale;
  }

  return image.slice([beginHeight, beginWidth, 0], [size, size, 3]);
};

export const capture = (
  rasterElement: RasterElement,
  preprocessing: PreprocessingDefinition,
  grayscale?: boolean,
) =>
  tf.tidy(() => {
    const pixels = tf.browser.fromPixels(rasterElement);
    const cropped = cropTensor(pixels, grayscale);
    const resized = tf.image.resizeBilinear(
      cropped,
      [preprocessing.imageSize, preprocessing.imageSize],
      true,
    );
    const batched = resized.expandDims(0) as tf.Tensor4D;
    return normalizeImage(batched, preprocessing.normalization);
  });
