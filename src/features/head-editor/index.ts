// Types
export type {
  HeadLayerDefinition,
  HeadLayerInstance,
  HeadConfig,
  ShapeResult,
  LayerCategory,
  CategoryColors,
} from "./types";

// Layer definitions
export {
  headLayerDefinitions,
  getHeadLayerDefinition,
  getHeadLayerTypes,
  getHeadLayersByCategory,
  ACTIVATION_OPTIONS,
} from "./definitions/head-layer-definitions";

// Categories
export {
  headLayerCategories,
  getLayerCategoryColors,
  getOrderedCategories,
} from "./definitions/categories";

// Parameter utilities
export {
  getDefaultParams,
  validateParameterValues,
  shouldShowParameter,
  getVisibleParameters,
} from "./definitions/parameters";

// Engine — shape computation
export { computeHeadShapes } from "./engine/shape-computation";
export type { ShapeComputationResult } from "./engine/shape-computation";

// Engine — layer builder
export { buildTfjsLayer, buildHeadFromConfig } from "./engine/layer-builder";

// Engine — default config
export { createDefaultHeadConfig } from "./engine/default-config";
