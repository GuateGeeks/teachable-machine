import * as tf from "@tensorflow/tfjs";
import type { Metadata, ModelOptions, ClassifierInputSource } from "../types";
import { preprocessingDefinition } from "../definitions";
import { predictAll, predictTopK } from "../engine";
import { fillMetadata, processMetadata } from "./metadata";

export class CustomMobileNet {
  protected truncatedModel?: tf.LayersModel;
  protected _metadata: Metadata;
  public model: tf.LayersModel;

  constructor(model: tf.LayersModel, metadata: Partial<Metadata>) {
    this.model = model;
    this._metadata = fillMetadata(metadata);
  }

  static get EXPECTED_IMAGE_SIZE() {
    return preprocessingDefinition.imageSize;
  }

  public getMetadata() {
    return this._metadata;
  }

  public getTotalClasses() {
    const output = this.model.output as tf.SymbolicTensor;
    return output.shape[1] ?? 0;
  }

  public getClassLabels() {
    return this._metadata.labels;
  }

  public async predictTopK(
    image: ClassifierInputSource,
    maxPredictions = 10,
    flipped = false,
  ) {
    return predictTopK(
      this.model,
      this._metadata.labels,
      image,
      preprocessingDefinition,
      maxPredictions,
      this._metadata.grayscale,
      flipped,
    );
  }

  public async predict(image: ClassifierInputSource, flipped = false) {
    return predictAll(
      this.model,
      this._metadata.labels,
      image,
      preprocessingDefinition,
      this._metadata.grayscale,
      flipped,
    );
  }

  public dispose() {
    this.model?.dispose();
  }
}

export const load = async (model: string, metadata?: string | Metadata) => {
  const customModel = await tf.loadLayersModel(model);
  const metadataJSON = metadata ? await processMetadata(metadata) : null;
  return new CustomMobileNet(customModel, metadataJSON ?? {});
};

export const loadFromFiles = async (
  model: File,
  weights: File,
  metadata: File,
) => {
  const customModel = await tf.loadLayersModel(
    tf.io.browserFiles([model, weights]),
  );
  const metadataFile = await new Response(metadata).json();
  const metadataJSON = metadata ? await processMetadata(metadataFile) : null;
  return new CustomMobileNet(customModel, metadataJSON ?? {});
};

export const loadTruncatedMobileNet = async (modelOptions?: ModelOptions) => {
  const { loadTruncatedBackbone } = await import("../engine");
  const { model } = await loadTruncatedBackbone(modelOptions);
  return model;
};
