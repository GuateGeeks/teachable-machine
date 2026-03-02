import type { PreprocessingDefinition } from "../types";

export const IMAGE_SIZE = 224;

export const NORMALIZATION = {
  divisor: 127,
  offset: 1,
};

export const preprocessingDefinition: PreprocessingDefinition = {
  imageSize: IMAGE_SIZE,
  normalization: NORMALIZATION,
};
