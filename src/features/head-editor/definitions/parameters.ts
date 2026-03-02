import type { ParameterDefinition } from "../types";
import { headLayerDefinitions } from "./head-layer-definitions";

type LayerParamValue = string | number | boolean;

/**
 * Extract default parameter values for a given layer type.
 * Ported from BlockDL's `getDefaultParams()`.
 */
export const getDefaultParams = (
  layerType: string,
): Record<string, LayerParamValue> => {
  const definition = headLayerDefinitions[layerType];
  if (!definition) return {};

  const defaults: Record<string, LayerParamValue> = {};
  for (const param of definition.parameters) {
    if (param.default !== undefined) {
      defaults[param.key] = param.default;
    }
  }
  return defaults;
};

/**
 * Validate parameter values against their definitions.
 * Ported from BlockDL's `validateParameterValues()`.
 */
export const validateParameterValues = (
  layerType: string,
  params: Record<string, unknown>,
): { isValid: boolean; errors: string[] } => {
  const definition = headLayerDefinitions[layerType];
  if (!definition) {
    return { isValid: false, errors: [`Unknown layer type: ${layerType}`] };
  }

  const errors: string[] = [];

  for (const paramDef of definition.parameters) {
    const value = params[paramDef.key];

    // Check required
    if (
      paramDef.validation?.required &&
      (value === undefined || value === "")
    ) {
      errors.push(`${paramDef.label} is required`);
      continue;
    }

    if (value === undefined) continue;

    // Check number range
    if (paramDef.type === "number") {
      const numValue = Number(value);
      if (isNaN(numValue)) {
        errors.push(`${paramDef.label} must be a number`);
        continue;
      }
      if (
        paramDef.validation?.min !== undefined &&
        numValue < paramDef.validation.min
      ) {
        errors.push(
          `${paramDef.label} must be at least ${paramDef.validation.min}`,
        );
      }
      if (
        paramDef.validation?.max !== undefined &&
        numValue > paramDef.validation.max
      ) {
        errors.push(
          `${paramDef.label} must be at most ${paramDef.validation.max}`,
        );
      }
    }

    // Check select options
    if (paramDef.type === "select" && paramDef.options) {
      const stringValue = String(value);
      const validValues = paramDef.options.map((opt) => opt.value);
      if (!validValues.includes(stringValue)) {
        errors.push(
          `${paramDef.label} must be one of: ${validValues.join(", ")}`,
        );
      }
    }

    // Check text pattern
    if (paramDef.type === "text" && paramDef.validation?.pattern) {
      const regex = new RegExp(paramDef.validation.pattern);
      if (!regex.test(String(value))) {
        errors.push(`${paramDef.label} does not match required pattern`);
      }
    }
  }

  return { isValid: errors.length === 0, errors };
};

/**
 * Check whether a parameter should be visible given current parameter values.
 * Supports `conditional.showWhen` from ParameterDefinition.
 */
export const shouldShowParameter = (
  paramDef: ParameterDefinition,
  currentParams: Record<string, unknown>,
): boolean => {
  if (!paramDef.conditional?.showWhen) return true;

  for (const [key, expected] of Object.entries(paramDef.conditional.showWhen)) {
    const current = String(currentParams[key] ?? "");
    if (Array.isArray(expected)) {
      if (!expected.includes(current)) return false;
    } else {
      if (current !== expected) return false;
    }
  }
  return true;
};

/**
 * Get the visible parameters for a layer given current param values.
 */
export const getVisibleParameters = (
  layerType: string,
  currentParams: Record<string, unknown>,
): ParameterDefinition[] => {
  const definition = headLayerDefinitions[layerType];
  if (!definition) return [];

  return definition.parameters.filter((p) =>
    shouldShowParameter(p, currentParams),
  );
};
