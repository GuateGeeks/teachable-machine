import type { HeadLayerInstance, ShapeResult } from "../types";
import { headLayerDefinitions } from "../definitions/head-layer-definitions";

export interface ShapeComputationResult {
  shapes: ShapeResult[];
  isValid: boolean;
}

/**
 * Propagates shapes through a sequential list of head layers.
 *
 * Much simpler than BlockDL's DAG-based shape-computation.ts:
 * - No topological sort needed (layers are already in order)
 * - Single input per layer (sequential, not multi-input)
 * - Shapes flow linearly: backbone → layer 1 → layer 2 → ... → output
 */
export const computeHeadShapes = (
  layers: HeadLayerInstance[],
  backboneOutputShape: number[],
): ShapeComputationResult => {
  const shapes: ShapeResult[] = [];
  let currentShape = backboneOutputShape;
  let isValid = true;

  for (const layer of layers) {
    const definition = headLayerDefinitions[layer.type];

    if (!definition) {
      shapes.push({
        layerId: layer.id,
        outputShape: null,
        error: `Unknown layer type: ${layer.type}`,
      });
      isValid = false;
      continue;
    }

    // Validate inputs
    const validation = definition.validateInputs(currentShape, layer.params);
    if (!validation.isValid) {
      shapes.push({
        layerId: layer.id,
        outputShape: null,
        error: validation.errorMessage ?? "Invalid input shape",
      });
      isValid = false;
      continue;
    }

    // Compute output shape
    const outputShape = definition.computeShape(currentShape, layer.params);
    if (!outputShape) {
      shapes.push({
        layerId: layer.id,
        outputShape: null,
        error: "Could not compute output shape",
      });
      isValid = false;
      continue;
    }

    shapes.push({ layerId: layer.id, outputShape });
    currentShape = outputShape;
  }

  return { shapes, isValid };
};
