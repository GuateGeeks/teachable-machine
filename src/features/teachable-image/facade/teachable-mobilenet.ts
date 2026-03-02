import * as tf from "@tensorflow/tfjs";
import type { CustomCallbackArgs } from "@tensorflow/tfjs";
import type {
  ClassifierInputSource,
  Metadata,
  ModelOptions,
  TrainingParameters,
} from "../types";
import type { HeadConfig } from "../../head-editor/types";
import type { TensorContainer } from "@tensorflow/tfjs-core/dist/tensor_types";
import seedrandom from "seedrandom";
import type { prng } from "seedrandom";
import { preprocessingDefinition, trainingDefinition } from "../definitions";
import { capture } from "../preprocessing";
import { createTrainingDatasets, trainClassifier } from "../engine";
import { CustomMobileNet, loadTruncatedMobileNet } from "./custom-mobilenet";

const isTensor = (value: unknown): value is tf.Tensor =>
  !!value &&
  typeof (value as tf.Tensor).dataId === "object" &&
  typeof (value as tf.Tensor).shape === "object";

export class TeachableMobileNet extends CustomMobileNet {
  protected trainingModel?: tf.LayersModel;
  protected trainDataset?: tf.data.Dataset<TensorContainer>;
  protected validationDataset?: tf.data.Dataset<TensorContainer>;
  private stopTrainingResolve?: () => void;
  private totalSamples = 0;
  public examples: Float32Array[][] = [];
  private seed?: prng;

  constructor(truncated: tf.LayersModel, metadata: Partial<Metadata>) {
    super(tf.sequential(), metadata);
    this.truncatedModel = truncated;
    this.prepareDataset();
  }

  public get isTrained() {
    return !!this.model && !!this.model.layers && this.model.layers.length > 1;
  }

  public get isPrepared() {
    return !!this.trainDataset && !!this.validationDataset;
  }

  public get numClasses(): number {
    return this._metadata.labels.length;
  }

  /** Get the backbone output shape (excluding batch dim) for head editor */
  public get backboneOutputShape(): number[] {
    if (!this.truncatedModel) return [];
    const shape = this.truncatedModel.outputs[0].shape.slice(1);
    return shape.filter((d): d is number => d != null);
  }

  public get asSequentialModel() {
    return this.model as tf.Sequential;
  }

  public async addExample(
    className: number,
    sample: HTMLImageElement | HTMLCanvasElement | tf.Tensor,
  ) {
    if (!this.truncatedModel) {
      throw new Error("Truncated model not initialized");
    }

    if (!this.examples[className]) {
      throw new Error(`Class index ${className} is out of range`);
    }

    const captured = isTensor(sample)
      ? sample
      : capture(sample, preprocessingDefinition, this._metadata.grayscale);
    const example = this.truncatedModel.predict(captured) as tf.Tensor;

    const activation = example.dataSync() as Float32Array;
    if (!isTensor(sample)) {
      captured.dispose();
    }
    example.dispose();

    this.examples[className].push(activation);
    this.totalSamples += 1;
  }

  public async predict(image: ClassifierInputSource, flipped = false) {
    if (!this.model) {
      throw new Error("Model has not been trained yet, call train() first");
    }
    return super.predict(image, flipped);
  }

  public async predictTopK(
    image: ClassifierInputSource,
    maxPredictions = 10,
    flipped = false,
  ) {
    if (!this.model) {
      throw new Error("Model has not been trained yet, call train() first");
    }
    return super.predictTopK(image, maxPredictions, flipped);
  }

  public prepare() {
    if (this.examples.length === 0) {
      this.prepareDataset();
    }

    this.examples.forEach((classExamples, index) => {
      if (!classExamples || classExamples.length === 0) {
        throw new Error(
          `Add some examples before training. Class ${index} is empty.`,
        );
      }
    });

    const datasets = createTrainingDatasets(
      this.examples,
      this.numClasses,
      trainingDefinition.validationFraction,
      this.seed,
    );

    this.trainDataset =
      datasets.trainDataset as tf.data.Dataset<TensorContainer>;
    this.validationDataset =
      datasets.validationDataset as tf.data.Dataset<TensorContainer>;
  }

  public async train(
    params: TrainingParameters,
    callbacks: CustomCallbackArgs = {},
    headConfig?: HeadConfig,
  ) {
    const originalOnTrainEnd = callbacks.onTrainEnd || (() => {});
    callbacks.onTrainEnd = (logs) => {
      if (this.stopTrainingResolve) {
        this.stopTrainingResolve();
        this.stopTrainingResolve = undefined;
      }
      originalOnTrainEnd(logs);
    };

    if (!this.isPrepared) {
      this.prepare();
    }

    const numLabels = this.getLabels().length;
    if (numLabels !== this.numClasses) {
      throw new Error(
        `Cannot train: has ${numLabels} labels and ${this.numClasses} classes`,
      );
    }

    if (!this.truncatedModel) {
      throw new Error("Truncated model not initialized");
    }

    const result = await trainClassifier(
      this.truncatedModel,
      this.examples,
      this.numClasses,
      params,
      trainingDefinition.validationFraction,
      callbacks,
      this.seed,
      headConfig,
    );

    this.trainingModel = result.trainingModel;
    this.model = result.model;

    return result.model;
  }

  public prepareDataset() {
    this.examples = Array.from({ length: this.numClasses }, () => []);
    this.totalSamples = 0;
  }

  public setLabel(index: number, label: string) {
    this._metadata.labels[index] = label;
  }

  public setLabels(labels: string[]) {
    this._metadata.labels = labels;
    this.prepareDataset();
  }

  public getLabel(index: number) {
    return this._metadata.labels[index];
  }

  public getLabels() {
    return this._metadata.labels;
  }

  public setName(name: string) {
    this._metadata.modelName = name;
  }

  public getName() {
    return this._metadata.modelName;
  }

  public stopTraining() {
    if (!this.trainingModel) {
      return Promise.resolve();
    }

    const promise = new Promise<void>((resolve) => {
      this.trainingModel!.stopTraining = true;
      this.stopTrainingResolve = resolve;
    });

    return promise;
  }

  public dispose() {
    this.trainingModel?.dispose();
    super.dispose();
  }

  public async calculateAccuracyPerClass() {
    if (!this.validationDataset || !this.trainingModel) {
      throw new Error("Validation data or training model missing");
    }

    const validationXs = this.validationDataset.mapAsync(async (dataset) => {
      return (dataset as { xs: TensorContainer; ys: TensorContainer }).xs;
    });
    const validationYs = this.validationDataset.mapAsync(async (dataset) => {
      return (dataset as { xs: TensorContainer; ys: TensorContainer }).ys;
    });

    const batchSize = Math.min(validationYs.size, 32);
    const iterations = Math.ceil(validationYs.size / batchSize);

    const batchesX = validationXs.batch(batchSize);
    const batchesY = validationYs.batch(batchSize);
    const itX = await batchesX.iterator();
    const itY = await batchesY.iterator();
    const allX: tf.Tensor[] = [];
    const allY: tf.Tensor[] = [];

    for (let i = 0; i < iterations; i += 1) {
      const batchedXTensor = await itX.next();
      const batchedXPredictionTensor = this.trainingModel.predict(
        batchedXTensor.value,
      ) as tf.Tensor;
      const argMaxX = batchedXPredictionTensor.argMax(1);
      allX.push(argMaxX);

      const batchedYTensor = await itY.next();
      const argMaxY = batchedYTensor.value.argMax(1);
      allY.push(argMaxY);

      batchedXTensor.value.dispose();
      batchedXPredictionTensor.dispose();
      batchedYTensor.value.dispose();
    }

    const reference = tf.concat(allY);
    const predictions = tf.concat(allX);

    if (iterations !== 1) {
      allX.forEach((tensor) => tensor.dispose());
      allY.forEach((tensor) => tensor.dispose());
    }

    return { reference, predictions };
  }

  public setSeed(seed: string) {
    this.seed = seedrandom(seed);
  }
}

export const createTeachable = async (
  metadata: Partial<Metadata>,
  modelOptions?: ModelOptions,
) => {
  const mobilenet = await loadTruncatedMobileNet(modelOptions);
  return new TeachableMobileNet(mobilenet, metadata);
};
