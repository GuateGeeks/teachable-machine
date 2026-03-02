import { useCallback } from "react";
import type { ParameterDefinition } from "../../teachable-image/types/definitions";
import { getVisibleParameters } from "../definitions/parameters";
import { useHeadEditorStore } from "../store/head-editor-store";

interface LayerParamEditorProps {
  layerId: string;
  layerType: string;
  params: Record<string, string | number | boolean>;
}

export function LayerParamEditor({
  layerId,
  layerType,
  params,
}: LayerParamEditorProps) {
  const updateLayerParam = useHeadEditorStore(
    (state) => state.updateLayerParam,
  );

  const visibleParams = getVisibleParameters(
    layerType,
    params as Record<string, unknown>,
  );

  const handleChange = useCallback(
    (key: string, value: string | number | boolean) => {
      updateLayerParam(layerId, key, value);
    },
    [layerId, updateLayerParam],
  );

  if (visibleParams.length === 0) {
    return <p className="he-param-empty">No configurable parameters</p>;
  }

  return (
    <div className="he-param-grid">
      {visibleParams.map((paramDef) => (
        <ParamField
          key={paramDef.key}
          paramDef={paramDef}
          value={params[paramDef.key]}
          onChange={(value) => handleChange(paramDef.key, value)}
        />
      ))}
    </div>
  );
}

interface ParamFieldProps {
  paramDef: ParameterDefinition;
  value: string | number | boolean | undefined;
  onChange: (value: string | number | boolean) => void;
}

function ParamField({ paramDef, value, onChange }: ParamFieldProps) {
  const currentValue = value ?? paramDef.default ?? "";

  if (paramDef.type === "select" && paramDef.options) {
    return (
      <label className="he-param-field">
        <span className="he-param-label">{paramDef.label}</span>
        <select
          className="he-param-select"
          value={String(currentValue)}
          onChange={(e) => onChange(e.target.value)}
          title={paramDef.description}
        >
          {paramDef.options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </label>
    );
  }

  if (paramDef.type === "boolean") {
    const checked =
      currentValue === true || currentValue === "true" || currentValue === 1;
    return (
      <label className="he-param-field he-param-field--inline">
        <input
          type="checkbox"
          className="he-param-checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
          title={paramDef.description}
        />
        <span className="he-param-label">{paramDef.label}</span>
      </label>
    );
  }

  // number or text
  const isNumber = paramDef.type === "number";
  return (
    <label className="he-param-field">
      <span className="he-param-label">{paramDef.label}</span>
      <input
        type={isNumber ? "number" : "text"}
        className="he-param-input"
        value={String(currentValue)}
        min={paramDef.validation?.min}
        max={paramDef.validation?.max}
        step={
          isNumber
            ? paramDef.validation?.min === 0 &&
              (paramDef.validation?.max ?? 1) <= 1
              ? 0.05
              : 1
            : undefined
        }
        onChange={(e) => {
          const raw = e.target.value;
          if (isNumber && raw !== "") {
            onChange(Number(raw));
          } else {
            onChange(raw);
          }
        }}
        title={paramDef.description}
      />
    </label>
  );
}
