import * as tf from "@tensorflow/tfjs";
import type { prng } from "seedrandom";
import type { HeadConfig, HeadLayerInstance } from "../types";

/**
 * Converts a single HeadLayerInstance to a TFJS layer.
 *
 * This replaces BlockDL's generateCode — we execute directly instead of
 * generating Python/Keras code.
 */
type TfjsInitializer = ReturnType<typeof tf.initializers.varianceScaling>;

export const buildTfjsLayer = (
  instance: HeadLayerInstance,
  options?: {
    isFirstLayer?: boolean;
    inputShape?: number[];
    kernelInitializer?: TfjsInitializer;
  },
): tf.layers.Layer => {
  const { isFirstLayer, inputShape, kernelInitializer } = options ?? {};

  switch (instance.type) {
    case "Dense": {
      const units = Number(instance.params.units) || 128;
      const activation = String(instance.params.activation || "linear");
      const useBias = String(instance.params.use_bias) !== "false";

      return tf.layers.dense({
        units,
        activation: activation as
          | "relu"
          | "sigmoid"
          | "tanh"
          | "linear"
          | "softmax"
          | "elu",
        useBias,
        ...(isFirstLayer && inputShape ? { inputShape } : {}),
        ...(kernelInitializer ? { kernelInitializer } : {}),
      });
    }

    case "Dropout": {
      const rate = Number(instance.params.rate) ?? 0.5;
      return tf.layers.dropout({
        rate,
        ...(isFirstLayer && inputShape ? { inputShape } : {}),
      });
    }

    case "BatchNormalization": {
      const axis = Number(instance.params.axis) ?? -1;
      const momentum = Number(instance.params.momentum) ?? 0.99;
      const epsilon = Number(instance.params.epsilon) ?? 0.001;
      const center = instance.params.center !== false;
      const scale = instance.params.scale !== false;

      return tf.layers.batchNormalization({
        axis,
        momentum,
        epsilon,
        center,
        scale,
        ...(isFirstLayer && inputShape ? { inputShape } : {}),
      });
    }

    case "Activation": {
      const activationFn = String(
        instance.params.activation_function || "relu",
      );
      return tf.layers.activation({
        activation: activationFn as
          | "relu"
          | "sigmoid"
          | "tanh"
          | "linear"
          | "softmax"
          | "elu",
        ...(isFirstLayer && inputShape ? { inputShape } : {}),
      });
    }

    case "Flatten": {
      return tf.layers.flatten({
        ...(isFirstLayer && inputShape ? { inputShape } : {}),
      });
    }

    default:
      throw new Error(`Unknown head layer type: ${instance.type}`);
  }
};

/**
 * Converts a HeadConfig into a tf.Sequential model.
 *
 * This replaces the hardcoded `createClassifierHead()` in engine/train.ts.
 * The final softmax output layer is always auto-appended — users cannot
 * accidentally break the classification output.
 */
export const buildHeadFromConfig = (
  config: HeadConfig,
  inputSize: number,
  numClasses: number,
  seed?: prng,
): tf.Sequential => {
  const initializer = seed
    ? tf.initializers.varianceScaling({ seed: 3.14 })
    : tf.initializers.varianceScaling({});

  const model = tf.sequential();

  for (let i = 0; i < config.layers.length; i++) {
    const layer = config.layers[i];
    const isFirst = i === 0;

    model.add(
      buildTfjsLayer(layer, {
        isFirstLayer: isFirst,
        inputShape: isFirst ? [inputSize] : undefined,
        kernelInitializer: layer.type === "Dense" ? initializer : undefined,
      }),
    );
  }

  // Always append the final classification output layer
  model.add(
    tf.layers.dense({
      units: numClasses,
      activation: "softmax",
      kernelInitializer: initializer,
      useBias: false,
      ...(config.layers.length === 0 ? { inputShape: [inputSize] } : {}),
    }),
  );

  return model;
};
