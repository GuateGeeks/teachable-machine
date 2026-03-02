import * as tf from "@tensorflow/tfjs";
import type { CustomCallbackArgs } from "@tensorflow/tfjs";
import type { TrainingParameters } from "../types";
import type { HeadConfig } from "../../head-editor/types";
import { buildHeadFromConfig } from "../../head-editor/engine/layer-builder";
import type { prng } from "seedrandom";

export interface Sample {
  data: Float32Array;
  label: number[];
}

export interface DatasetSplit {
  trainDataset: tf.data.Dataset<{ xs: Float32Array; ys: number[] }>;
  validationDataset: tf.data.Dataset<{ xs: Float32Array; ys: number[] }>;
}

const flatOneHot = (label: number, numClasses: number) => {
  const labelOneHot = new Array(numClasses).fill(0) as number[];
  labelOneHot[label] = 1;
  return labelOneHot;
};

const fisherYates = <T>(array: T[], seed?: prng) => {
  const length = array.length;
  const shuffled = array.slice();

  for (let i = length - 1; i > 0; i -= 1) {
    const randomIndex = seed
      ? Math.floor(seed() * (i + 1))
      : Math.floor(Math.random() * (i + 1));

    [shuffled[i], shuffled[randomIndex]] = [shuffled[randomIndex], shuffled[i]];
  }

  return shuffled;
};

export const createTrainingDatasets = (
  examples: Float32Array[][],
  numClasses: number,
  validationFraction: number,
  seed?: prng,
): DatasetSplit => {
  examples.forEach((classExamples, index) => {
    if (!classExamples || classExamples.length === 0) {
      throw new Error(
        `Add some examples before training. Class ${index} is empty.`,
      );
    }
  });

  const shuffledPerClass = examples.map((classExamples) =>
    fisherYates(classExamples, seed),
  );

  let trainDataset: Sample[] = [];
  let validationDataset: Sample[] = [];

  for (let i = 0; i < shuffledPerClass.length; i += 1) {
    const label = flatOneHot(i, numClasses);
    const classLength = shuffledPerClass[i].length;
    const numValidation = Math.ceil(validationFraction * classLength);
    const numTrain = classLength - numValidation;

    const classTrain = shuffledPerClass[i]
      .slice(0, numTrain)
      .map((dataArray) => ({ data: dataArray, label }));

    const classValidation = shuffledPerClass[i]
      .slice(numTrain)
      .map((dataArray) => ({ data: dataArray, label }));

    trainDataset = trainDataset.concat(classTrain);
    validationDataset = validationDataset.concat(classValidation);
  }

  trainDataset = fisherYates(trainDataset, seed);
  validationDataset = fisherYates(validationDataset, seed);

  const trainX = tf.data.array(trainDataset.map((sample) => sample.data));
  const validationX = tf.data.array(
    validationDataset.map((sample) => sample.data),
  );
  const trainY = tf.data.array(trainDataset.map((sample) => sample.label));
  const validationY = tf.data.array(
    validationDataset.map((sample) => sample.label),
  );

  return {
    trainDataset: tf.data.zip({ xs: trainX, ys: trainY }),
    validationDataset: tf.data.zip({ xs: validationX, ys: validationY }),
  };
};

const createClassifierHead = (
  inputSize: number,
  numClasses: number,
  denseUnits: number,
  seed?: prng,
) => {
  const initializer = seed
    ? tf.initializers.varianceScaling({ seed: 3.14 })
    : tf.initializers.varianceScaling({});

  return tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [inputSize],
        units: denseUnits,
        activation: "relu",
        kernelInitializer: initializer,
        useBias: true,
      }),
      tf.layers.dense({
        units: numClasses,
        activation: "softmax",
        kernelInitializer: initializer,
        useBias: false,
      }),
    ],
  });
};

export const trainClassifier = async (
  truncatedModel: tf.LayersModel,
  examples: Float32Array[][],
  numClasses: number,
  params: TrainingParameters,
  validationFraction: number,
  callbacks: CustomCallbackArgs = {},
  seed?: prng,
  headConfig?: HeadConfig,
) => {
  if (!(params.batchSize > 0)) {
    throw new Error("Batch size must be a positive number");
  }

  const datasets = createTrainingDatasets(
    examples,
    numClasses,
    validationFraction,
    seed,
  );

  const inputShape = truncatedModel.outputs[0].shape.slice(1);
  if (inputShape.some((dimension) => dimension == null)) {
    throw new Error("Truncated model output shape is not fully defined");
  }
  const inputSize = tf.util.sizeFromShape(inputShape as number[]);

  const trainingModel = headConfig
    ? buildHeadFromConfig(headConfig, inputSize, numClasses, seed)
    : createClassifierHead(inputSize, numClasses, params.denseUnits, seed);

  const optimizer = tf.train.adam(params.learningRate);
  trainingModel.compile({
    optimizer,
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  const trainData = datasets.trainDataset.batch(params.batchSize);
  const validationData = datasets.validationDataset.batch(params.batchSize);

  const history = await trainingModel.fitDataset(trainData, {
    epochs: params.epochs,
    validationData,
    callbacks,
  });

  const jointModel = tf.sequential();
  jointModel.add(truncatedModel);
  jointModel.add(trainingModel);

  optimizer.dispose();

  return {
    model: jointModel,
    trainingModel,
    history,
  };
};
