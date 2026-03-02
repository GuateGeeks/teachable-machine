import { Undo2, Redo2, RotateCcw } from "lucide-react";
import { useHeadEditorStore } from "../store/head-editor-store";
import { LayerCard } from "./LayerCard";
import { LayerPalette } from "./LayerPalette";
import "./head-editor.css";

export function HeadEditor() {
  const layers = useHeadEditorStore((s) => s.layers);
  const shapes = useHeadEditorStore((s) => s.shapes);
  const isValid = useHeadEditorStore((s) => s.isValid);
  const backboneOutputShape = useHeadEditorStore((s) => s.backboneOutputShape);
  const numClasses = useHeadEditorStore((s) => s.numClasses);
  const undo = useHeadEditorStore((s) => s.undo);
  const redo = useHeadEditorStore((s) => s.redo);
  const canUndo = useHeadEditorStore((s) => s.canUndo);
  const canRedo = useHeadEditorStore((s) => s.canRedo);
  const resetToDefault = useHeadEditorStore((s) => s.resetToDefault);

  return (
    <div className="he-root">
      <div className="he-toolbar">
        <div className="he-toolbar-left">
          <h3 className="he-title">Classifier Head</h3>
          {backboneOutputShape.length > 0 && (
            <span className="he-shape-badge" title="Backbone output shape">
              Input: [{backboneOutputShape.join(", ")}]
            </span>
          )}
          <span
            className={`he-status-badge ${isValid ? "he-status-badge--valid" : "he-status-badge--invalid"}`}
          >
            {isValid ? "Valid" : "Has errors"}
          </span>
        </div>
        <div className="he-toolbar-right">
          <button
            className="he-icon-btn"
            onClick={undo}
            disabled={!canUndo()}
            aria-label="Undo"
            title="Undo (Ctrl+Z)"
          >
            <Undo2 size={16} />
          </button>
          <button
            className="he-icon-btn"
            onClick={redo}
            disabled={!canRedo()}
            aria-label="Redo"
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 size={16} />
          </button>
          <button
            className="he-icon-btn"
            onClick={() => resetToDefault()}
            aria-label="Reset to default"
            title="Reset to default architecture"
          >
            <RotateCcw size={16} />
          </button>
        </div>
      </div>

      <div className="he-body">
        <div className="he-layer-list" role="list" aria-label="Layer stack">
          {layers.length === 0 && (
            <div className="he-empty">
              <p>No hidden layers. Add layers from the palette.</p>
              <p className="he-empty-hint">
                The output softmax layer is auto-appended.
              </p>
            </div>
          )}
          {layers.map((layer, index) => (
            <LayerCard
              key={layer.id}
              layer={layer}
              index={index}
              totalLayers={layers.length}
              shapeResult={shapes.find((s) => s.layerId === layer.id)}
            />
          ))}

          {/* Auto-appended output indicator */}
          <div
            className="he-output-layer"
            aria-label="Auto-appended output layer"
          >
            <span className="he-output-icon">&#x1F3AF;</span>
            <span className="he-output-text">
              Dense({numClasses}, softmax) — auto-appended
            </span>
          </div>
        </div>

        <LayerPalette />
      </div>
    </div>
  );
}
