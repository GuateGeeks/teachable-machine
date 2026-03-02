import type { SelectOption } from "../../teachable-image/types/definitions";
import type { HeadLayerDefinition } from "../types";

/**
 * Activation function options shared between Dense and Activation layers.
 * Ported from BlockDL's ACTIVATION_OPTIONS.
 */
export const ACTIVATION_OPTIONS: SelectOption[] = [
  {
    value: "linear",
    label: "Linear (None)",
    description: "No activation function",
  },
  { value: "relu", label: "ReLU", description: "Rectified Linear Unit" },
  { value: "sigmoid", label: "Sigmoid", description: "Sigmoid function" },
  { value: "tanh", label: "Tanh", description: "Hyperbolic Tangent" },
  {
    value: "softmax",
    label: "Softmax",
    description: "For probability distributions",
  },
  {
    value: "leaky_relu",
    label: "Leaky ReLU",
    description: "Leaky Rectified Linear Unit",
  },
  { value: "elu", label: "ELU", description: "Exponential Linear Unit" },
];

/**
 * Layer definitions for the classifier head editor.
 *
 * Ported from BlockDL's `layer-definitions.ts`, adapted for sequential
 * (single-input) classifier heads. Only layers relevant to classifier
 * heads are included.
 *
 * Key differences from BlockDL:
 * - `computeShape(inputShape)` takes a single shape (not `inputShapes[][]`)
 * - `validateInputs(inputShape)` takes a single shape
 * - No `generateCode` — we execute directly via TFJS
 * - No `supportsMultiplier` — one instance per layer
 */
export const headLayerDefinitions: Record<string, HeadLayerDefinition> = {
  Dense: {
    metadata: {
      category: "core",
      icon: "🔗",
      description: "Fully connected layer",
      tags: ["dense", "fully-connected"],
    },
    parameters: [
      {
        key: "units",
        type: "number",
        label: "Units",
        description: "Number of neurons",
        default: 128,
        validation: { min: 1, max: 10000, required: true },
      },
      {
        key: "use_bias",
        type: "select",
        label: "Use Bias",
        description: "Whether to include a bias vector",
        default: "true",
        options: [
          { value: "true", label: "True", description: "Include bias terms" },
          { value: "false", label: "False", description: "No bias terms" },
        ],
      },
      {
        key: "activation",
        type: "select",
        label: "Activation",
        description: "Activation function to use",
        default: "relu",
        options: ACTIVATION_OPTIONS,
      },
    ],
    validateInputs: (inputShape) => {
      if (inputShape.length === 0) {
        return { isValid: false, errorMessage: "Dense layer requires input" };
      }
      if (inputShape.length > 2) {
        return {
          isValid: false,
          errorMessage:
            "Dense layer requires flat input (1D or 2D). Use Flatten layer before Dense for multi-dimensional inputs.",
        };
      }
      return { isValid: true };
    },
    computeShape: (inputShape, params) => {
      if (inputShape.length > 2) return null;
      const units = Number(params.units) || 128;
      return [units];
    },
  },

  Dropout: {
    metadata: {
      category: "regularization",
      icon: "🛡️",
      description: "Randomly sets input units to 0 during training",
      tags: ["dropout", "regularization"],
    },
    parameters: [
      {
        key: "rate",
        type: "number",
        label: "Dropout Rate",
        description: "Fraction of input units to drop",
        default: 0.5,
        validation: { min: 0, max: 1, required: true },
        ui: { tooltip: "Between 0 and 1, e.g., 0.5 drops 50% of inputs" },
      },
    ],
    validateInputs: () => ({ isValid: true }),
    computeShape: (inputShape) => inputShape,
  },

  BatchNormalization: {
    metadata: {
      category: "regularization",
      icon: "📊",
      description: "Batch normalization for training stability",
      tags: ["batch-norm", "normalization", "regularization"],
    },
    parameters: [
      {
        key: "axis",
        type: "number",
        label: "Axis",
        description: "Axis to normalize (usually -1 for last axis)",
        default: -1,
        validation: { min: -3, max: 3 },
        ui: {
          tooltip:
            "-1 for feature axis, 1 for channels-first, 3 for channels-last",
        },
      },
      {
        key: "momentum",
        type: "number",
        label: "Momentum",
        description: "Momentum for moving average",
        default: 0.99,
        validation: { min: 0, max: 1 },
        ui: {
          tooltip: "Higher values = slower updates to running statistics",
        },
      },
      {
        key: "epsilon",
        type: "number",
        label: "Epsilon",
        description: "Small constant to prevent division by zero",
        default: 0.001,
        validation: { min: 0.00001, max: 0.1 },
        ui: {
          tooltip: "Small value added to variance for numerical stability",
        },
      },
      {
        key: "center",
        type: "boolean",
        label: "Center",
        description: "Whether to use beta parameter (learnable bias)",
        default: true,
      },
      {
        key: "scale",
        type: "boolean",
        label: "Scale",
        description: "Whether to use gamma parameter (learnable scale)",
        default: true,
      },
    ],
    validateInputs: (inputShape) => {
      if (inputShape.length < 1) {
        return {
          isValid: false,
          errorMessage: "BatchNormalization layer requires at least 1D input",
        };
      }
      return { isValid: true };
    },
    computeShape: (inputShape) => inputShape,
  },

  Activation: {
    metadata: {
      category: "core",
      icon: "⚡",
      description: "Applies activation function",
      tags: ["activation", "nonlinearity"],
    },
    parameters: [
      {
        key: "activation_function",
        type: "select",
        label: "Activation Type",
        description: "Type of activation function",
        default: "relu",
        validation: { required: true },
        options: ACTIVATION_OPTIONS,
      },
    ],
    validateInputs: () => ({ isValid: true }),
    computeShape: (inputShape) => inputShape,
  },

  Flatten: {
    metadata: {
      category: "transformation",
      icon: "📏",
      description: "Flattens input into 1D array",
      tags: ["flatten", "reshape", "transformation"],
    },
    parameters: [],
    validateInputs: () => ({ isValid: true }),
    computeShape: (inputShape) => {
      return [inputShape.reduce((acc, dim) => acc * dim, 1)];
    },
  },
};

/** Get a layer definition by type, or undefined if not found */
export const getHeadLayerDefinition = (
  type: string,
): HeadLayerDefinition | undefined => headLayerDefinitions[type];

/** Get all available head layer types */
export const getHeadLayerTypes = (): string[] =>
  Object.keys(headLayerDefinitions);

/** Get all layers in a given category */
export const getHeadLayersByCategory = (
  category: string,
): { type: string; definition: HeadLayerDefinition }[] =>
  Object.entries(headLayerDefinitions)
    .filter(([, def]) => def.metadata.category === category)
    .map(([type, definition]) => ({ type, definition }));
