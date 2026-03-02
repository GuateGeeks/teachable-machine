import { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Trash2,
  GripVertical,
  ChevronRight,
} from "lucide-react";
import type { HeadLayerInstance, ShapeResult } from "../types";
import { headLayerDefinitions } from "../definitions/head-layer-definitions";
import { useHeadEditorStore } from "../store/head-editor-store";
import { LayerParamEditor } from "./LayerParamEditor";

/** Color map for categories (vanilla CSS — no Tailwind) */
const CATEGORY_STYLES: Record<
  string,
  { bg: string; border: string; text: string; accent: string }
> = {
  core: {
    bg: "#f8fafc",
    border: "#cbd5e1",
    text: "#334155",
    accent: "#475569",
  },
  regularization: {
    bg: "#fff1f2",
    border: "#fecdd3",
    text: "#9f1239",
    accent: "#e11d48",
  },
  transformation: {
    bg: "#fffbeb",
    border: "#fde68a",
    text: "#92400e",
    accent: "#d97706",
  },
};

const getCategoryStyle = (category: string) =>
  CATEGORY_STYLES[category] ?? CATEGORY_STYLES.core;

interface LayerCardProps {
  layer: HeadLayerInstance;
  index: number;
  totalLayers: number;
  shapeResult?: ShapeResult;
}

export function LayerCard({
  layer,
  index,
  totalLayers,
  shapeResult,
}: LayerCardProps) {
  const [expanded, setExpanded] = useState(false);
  const removeLayer = useHeadEditorStore((s) => s.removeLayer);
  const moveLayer = useHeadEditorStore((s) => s.moveLayer);

  const definition = headLayerDefinitions[layer.type];
  const category = definition?.metadata.category ?? "core";
  const style = getCategoryStyle(category);
  const icon = definition?.metadata.icon ?? "?";
  const hasError = shapeResult?.error != null;

  const summaryParts: string[] = [];
  if (layer.type === "Dense") {
    summaryParts.push(`${layer.params.units ?? 128} units`);
    if (layer.params.activation && layer.params.activation !== "linear") {
      summaryParts.push(String(layer.params.activation));
    }
  } else if (layer.type === "Dropout") {
    summaryParts.push(`rate=${layer.params.rate ?? 0.5}`);
  } else if (layer.type === "Activation") {
    summaryParts.push(String(layer.params.activation_function ?? "relu"));
  }

  return (
    <div
      className="he-layer-card"
      style={{
        background: hasError ? "#fef2f2" : style.bg,
        borderColor: hasError ? "#ef4444" : style.border,
      }}
      role="listitem"
    >
      <div className="he-layer-header">
        <span className="he-layer-grip" aria-hidden="true">
          <GripVertical size={14} />
        </span>

        <span className="he-layer-icon">{icon}</span>

        <span className="he-layer-type" style={{ color: style.text }}>
          {layer.type}
        </span>

        {summaryParts.length > 0 && (
          <span className="he-layer-summary">{summaryParts.join(" / ")}</span>
        )}

        {shapeResult?.outputShape && (
          <span className="he-layer-shape">
            [{shapeResult.outputShape.join(", ")}]
          </span>
        )}

        {hasError && (
          <span className="he-layer-error-badge" title={shapeResult?.error}>
            !!
          </span>
        )}

        <div className="he-layer-actions">
          <button
            className="he-icon-btn"
            onClick={() => moveLayer(index, index - 1)}
            disabled={index === 0}
            aria-label={`Move ${layer.type} up`}
            title="Move up"
          >
            <ChevronUp size={14} />
          </button>
          <button
            className="he-icon-btn"
            onClick={() => moveLayer(index, index + 1)}
            disabled={index === totalLayers - 1}
            aria-label={`Move ${layer.type} down`}
            title="Move down"
          >
            <ChevronDown size={14} />
          </button>
          <button
            className="he-icon-btn he-icon-btn--danger"
            onClick={() => removeLayer(layer.id)}
            aria-label={`Remove ${layer.type} layer`}
            title="Remove layer"
          >
            <Trash2 size={14} />
          </button>
          <button
            className="he-icon-btn"
            onClick={() => setExpanded(!expanded)}
            aria-label={expanded ? "Collapse parameters" : "Expand parameters"}
            aria-expanded={expanded}
            title={expanded ? "Collapse" : "Edit parameters"}
          >
            <ChevronRight
              size={14}
              style={{
                transform: expanded ? "rotate(90deg)" : "rotate(0deg)",
                transition: "transform 0.15s ease",
              }}
            />
          </button>
        </div>
      </div>

      {hasError && shapeResult?.error && (
        <div className="he-layer-error">{shapeResult.error}</div>
      )}

      {expanded && (
        <div className="he-layer-params">
          <LayerParamEditor
            layerId={layer.id}
            layerType={layer.type}
            params={layer.params}
          />
        </div>
      )}
    </div>
  );
}
