import type { TrainingDefinition } from "../types";

export const trainingDefinition: TrainingDefinition = {
  parameters: [
    {
      key: "epochs",
      type: "number",
      label: "Epochs",
      description: "Number of training passes over the dataset",
      default: 50,
      validation: { min: 1, max: 1000, required: true },
      ui: { order: 1 },
    },
    {
      key: "batchSize",
      type: "number",
      label: "Batch Size",
      description: "Samples per training batch",
      default: 16,
      validation: { min: 1, max: 256, required: true },
      ui: { order: 2 },
    },
    {
      key: "learningRate",
      type: "number",
      label: "Learning Rate",
      description: "Step size used by the optimizer",
      default: 0.001,
      validation: { min: 0.000001, max: 1, required: true },
      ui: { order: 3 },
    },
    {
      key: "denseUnits",
      type: "number",
      label: "Dense Units",
      description: "Units in the hidden dense layer of the classifier head",
      default: 100,
      validation: { min: 1, max: 1024, required: true },
      ui: { order: 4 },
    },
  ],
  validationFraction: 0.15,
  headArchitecture: "two_layer_dense",
};
