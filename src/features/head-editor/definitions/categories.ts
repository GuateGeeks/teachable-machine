import type { CategoryColors, LayerCategory } from "../types";

/**
 * Category color mappings using Tailwind CSS classes.
 * Subset of BlockDL's categories, covering only classifier head layer types.
 */
const categoryColorMap: Record<string, CategoryColors> = {
  core: {
    bg: "bg-slate-50",
    border: "border-slate-200",
    text: "text-slate-700",
    hover: "hover:border-slate-300 hover:shadow-slate-200/50",
  },
  regularization: {
    bg: "bg-rose-50",
    border: "border-rose-200",
    text: "text-rose-700",
    hover: "hover:border-rose-300 hover:shadow-rose-200/50",
  },
  transformation: {
    bg: "bg-amber-50",
    border: "border-amber-200",
    text: "text-amber-700",
    hover: "hover:border-amber-300 hover:shadow-amber-200/50",
  },
};

/**
 * Category definitions for the head editor.
 * Subset of BlockDL's 10 categories — only 3 are relevant for classifier heads.
 */
export const headLayerCategories: Record<string, LayerCategory> = {
  core: {
    key: "core",
    label: "Core Layers",
    icon: "🧱",
    description: "Dense, fully connected layers",
    colors: categoryColorMap.core,
  },
  regularization: {
    key: "regularization",
    label: "Regularization",
    icon: "🛡️",
    description: "Dropout, batch normalization",
    colors: categoryColorMap.regularization,
  },
  transformation: {
    key: "transformation",
    label: "Transformation",
    icon: "🔄",
    description: "Shape and data transformation",
    colors: categoryColorMap.transformation,
  },
};

/** Get colors for a layer type based on its category */
export const getLayerCategoryColors = (
  layerCategory: string,
): CategoryColors => {
  return categoryColorMap[layerCategory] ?? categoryColorMap.core;
};

/** Get all categories as an ordered array */
export const getOrderedCategories = (): LayerCategory[] =>
  Object.values(headLayerCategories);
