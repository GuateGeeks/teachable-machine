import * as tf from "@tensorflow/tfjs";
import type { ModelOptions } from "../types";
import { backboneDefinitions } from "../definitions";

type BackboneId = keyof typeof backboneDefinitions;

const DEFAULT_VERSION = 1;

const versionToBackboneId = (version: number): BackboneId => {
  if (version === 1) return "mobilenet_v1";
  if (version === 2) return "mobilenet_v2";
  throw new Error(`MobileNet V${version} doesn't exist`);
};

const isValidAlpha = (alpha: number, validAlphas: readonly number[]) =>
  validAlphas.includes(alpha);

const resolveAlpha = (
  alpha: number | undefined,
  validAlphas: readonly number[],
) => {
  if (alpha === undefined) return validAlphas[0];
  if (isValidAlpha(alpha, validAlphas)) return alpha;
  console.warn(
    `Invalid alpha. Options are: ${validAlphas
      .map((value) => value.toFixed(2))
      .join(", ")}.`,
  );
  return validAlphas[0];
};

export interface ResolvedBackboneConfig {
  checkpointUrl: string;
  trainingLayer: string;
  backboneId: BackboneId;
  alpha: number;
}

export const resolveBackboneConfig = (
  options?: ModelOptions,
): ResolvedBackboneConfig => {
  const resolvedOptions = options ?? {};

  if (resolvedOptions.checkpointUrl && resolvedOptions.trainingLayer) {
    if (resolvedOptions.alpha || resolvedOptions.version) {
      console.warn(
        "Checkpoint URL passed to modelOptions, alpha/version options are ignored",
      );
    }

    const version = resolvedOptions.version ?? DEFAULT_VERSION;
    const backboneId = versionToBackboneId(version);
    const definition = backboneDefinitions[backboneId];
    return {
      checkpointUrl: resolvedOptions.checkpointUrl,
      trainingLayer: resolvedOptions.trainingLayer,
      backboneId,
      alpha: definition.defaultAlpha,
    };
  }

  const version = resolvedOptions.version ?? DEFAULT_VERSION;
  const backboneId = versionToBackboneId(version);
  const definition = backboneDefinitions[backboneId];
  const validAlphas = definition.parameters[0]?.options?.map((option) =>
    Number(option.value),
  );

  if (!validAlphas || validAlphas.length === 0) {
    throw new Error(`No alpha options configured for ${backboneId}`);
  }

  const alpha = resolveAlpha(resolvedOptions.alpha, validAlphas);
  return {
    checkpointUrl: definition.resolveCheckpointUrl(alpha),
    trainingLayer: definition.trainingLayerName,
    backboneId,
    alpha,
  };
};

export const loadTruncatedBackbone = async (options?: ModelOptions) => {
  const { checkpointUrl, trainingLayer, backboneId } =
    resolveBackboneConfig(options);
  const definition = backboneDefinitions[backboneId];

  const mobilenet = await tf.loadLayersModel(checkpointUrl);
  const layer = mobilenet.getLayer(trainingLayer);
  const truncatedBase = tf.model({
    inputs: mobilenet.inputs,
    outputs: layer.output,
  });

  const model = tf.sequential();
  model.add(truncatedBase);

  if (definition.postTruncation === "flatten") {
    model.add(tf.layers.flatten());
  } else {
    model.add(tf.layers.globalAveragePooling2d({}));
  }

  return { model, backboneId, trainingLayer };
};
