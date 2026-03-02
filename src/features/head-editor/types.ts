export type {
  ParameterDefinition,
  ParameterType,
  SelectOption,
} from "../teachable-image/types/definitions";

/** Category color Tailwind classes for visual styling */
export interface CategoryColors {
  bg: string;
  border: string;
  text: string;
  hover: string;
}

/** Layer category for grouping and styling */
export interface LayerCategory {
  key: string;
  label: string;
  icon: string;
  description: string;
  colors: CategoryColors;
}

/**
 * A layer definition for the classifier head editor.
 *
 * Adapted from BlockDL's LayerDefinition with two simplifications:
 * - `computeShape` takes a single `inputShape` (sequential, not DAG)
 * - No `generateCode` (we execute directly via TFJS)
 */
export interface HeadLayerDefinition {
  metadata: {
    category: string;
    icon: string;
    description: string;
    tags: string[];
  };
  parameters: import("../teachable-image/types/definitions").ParameterDefinition[];
  validateInputs: (
    inputShape: number[],
    params: Record<string, unknown>,
  ) => { isValid: boolean; errorMessage?: string };
  computeShape: (
    inputShape: number[],
    params: Record<string, unknown>,
  ) => number[] | null;
}

/** A configured layer instance in the head sequence */
export interface HeadLayerInstance {
  id: string;
  type: string;
  params: Record<string, string | number | boolean>;
}

/** The full head configuration — output of the visual editor */
export interface HeadConfig {
  layers: HeadLayerInstance[];
}

/** Shape computation result for a single layer */
export interface ShapeResult {
  layerId: string;
  outputShape: number[] | null;
  error?: string;
}
