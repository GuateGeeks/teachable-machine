import type { HeadConfig } from "../types";

/**
 * Creates the default head configuration that matches the original
 * Teachable Machine Image 2-layer Dense head.
 *
 * Original architecture:
 *   Dense(128, relu, bias=true) → Dense(numClasses, softmax, bias=false)
 *
 * The final softmax Dense layer is always auto-appended by buildHeadFromConfig,
 * so the default config only contains the hidden layer.
 */
export const createDefaultHeadConfig = (denseUnits = 128): HeadConfig => ({
  layers: [
    {
      id: "default-dense-1",
      type: "Dense",
      params: { units: denseUnits, activation: "relu", use_bias: "true" },
    },
  ],
});
