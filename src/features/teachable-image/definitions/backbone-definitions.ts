import type { BackboneDefinition, ParameterDefinition } from "../types";

const IMAGE_SIZE = 224;

const MOBILENET_V1_ALPHAS = [0.25, 0.5, 0.75, 1.0] as const;
const MOBILENET_V2_ALPHAS = [0.35, 0.5, 0.75, 1.0] as const;

const buildAlphaOptions = (alphas: readonly number[]) =>
  alphas.map((alpha) => ({
    value: alpha.toFixed(2),
    label: alpha.toFixed(2),
  }));

const alphaParameter = (
  alphas: readonly number[],
  defaultAlpha: number,
): ParameterDefinition => ({
  key: "alpha",
  type: "select",
  label: "Alpha",
  description: "Width multiplier for MobileNet backbone",
  default: defaultAlpha.toFixed(2),
  validation: { required: true },
  options: buildAlphaOptions(alphas),
});

const formatV1Alpha = (alpha: number) => {
  let alphaString = alpha.toFixed(2);
  if (alphaString === "1.00") alphaString = "1.0";
  return alphaString;
};

const resolveV1CheckpointUrl = (alpha: number) =>
  `https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_${formatV1Alpha(alpha)}_${IMAGE_SIZE}/model.json`;

const resolveV2CheckpointUrl = (alpha: number) =>
  `https://storage.googleapis.com/teachable-machine-models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_${alpha.toFixed(2)}_${IMAGE_SIZE}_no_top/model.json`;

export const backboneDefinitions: Record<string, BackboneDefinition> = {
  mobilenet_v1: {
    id: "mobilenet_v1",
    metadata: {
      label: "MobileNet V1",
      description: "Lightweight CNN backbone for transfer learning",
    },
    parameters: [alphaParameter(MOBILENET_V1_ALPHAS, MOBILENET_V1_ALPHAS[0])],
    resolveCheckpointUrl: resolveV1CheckpointUrl,
    trainingLayerName: "conv_pw_13_relu",
    postTruncation: "flatten",
    inputSize: IMAGE_SIZE,
    defaultAlpha: MOBILENET_V1_ALPHAS[0],
  },
  mobilenet_v2: {
    id: "mobilenet_v2",
    metadata: {
      label: "MobileNet V2",
      description: "Improved MobileNet backbone with inverted residuals",
    },
    parameters: [alphaParameter(MOBILENET_V2_ALPHAS, MOBILENET_V2_ALPHAS[0])],
    resolveCheckpointUrl: resolveV2CheckpointUrl,
    trainingLayerName: "out_relu",
    postTruncation: "globalAveragePooling2d",
    inputSize: IMAGE_SIZE,
    defaultAlpha: MOBILENET_V2_ALPHAS[0],
  },
};

export const getBackboneDefinition = (id: string) => backboneDefinitions[id];
