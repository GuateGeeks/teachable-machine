import * as tf from "@tensorflow/tfjs";
import type {
  ClassifierInputSource,
  Prediction,
  PreprocessingDefinition,
} from "../types";
import { capture, cropTo } from "../preprocessing";

export const getTopKClasses = async (
  labels: string[],
  logits: tf.Tensor<tf.Rank>,
  topK = 3,
) => {
  const values = await logits.data();
  return tf.tidy(() => {
    const resolvedTopK = Math.min(topK, values.length);
    const valuesAndIndices: Array<{ value: number; index: number }> = [];

    for (let i = 0; i < values.length; i += 1) {
      valuesAndIndices.push({ value: values[i], index: i });
    }

    valuesAndIndices.sort((a, b) => b.value - a.value);

    const topClassesAndProbs: Prediction[] = [];
    for (let i = 0; i < resolvedTopK; i += 1) {
      const entry = valuesAndIndices[i];
      topClassesAndProbs.push({
        className: labels[entry.index],
        probability: entry.value,
      });
    }

    return topClassesAndProbs;
  });
};

export const predictAll = async (
  model: tf.LayersModel,
  labels: string[],
  image: ClassifierInputSource,
  preprocessing: PreprocessingDefinition,
  grayscale?: boolean,
  flipped = false,
) => {
  const croppedImage = cropTo(image, preprocessing.imageSize, flipped);

  const logits = tf.tidy(() => {
    const captured = capture(croppedImage, preprocessing, grayscale);
    return model.predict(captured);
  });

  const values = await (logits as tf.Tensor<tf.Rank>).data();

  const classes: Prediction[] = [];
  for (let i = 0; i < values.length; i += 1) {
    classes.push({
      className: labels[i],
      probability: values[i],
    });
  }

  tf.dispose(logits);
  return classes;
};

export const predictTopK = async (
  model: tf.LayersModel,
  labels: string[],
  image: ClassifierInputSource,
  preprocessing: PreprocessingDefinition,
  maxPredictions = 10,
  grayscale?: boolean,
  flipped = false,
) => {
  const croppedImage = cropTo(image, preprocessing.imageSize, flipped);

  const logits = tf.tidy(() => {
    const captured = capture(croppedImage, preprocessing, grayscale);
    return model.predict(captured);
  });

  const classes = await getTopKClasses(
    labels,
    logits as tf.Tensor<tf.Rank>,
    maxPredictions,
  );

  tf.dispose(logits);
  return classes;
};
