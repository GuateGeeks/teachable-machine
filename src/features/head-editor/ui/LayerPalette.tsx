import { Plus } from "lucide-react";
import { headLayerDefinitions } from "../definitions/head-layer-definitions";
import { getOrderedCategories } from "../definitions/categories";
import { useHeadEditorStore } from "../store/head-editor-store";

/** Category color map for vanilla CSS */
const PALETTE_COLORS: Record<
  string,
  { bg: string; border: string; text: string }
> = {
  core: { bg: "#f8fafc", border: "#cbd5e1", text: "#334155" },
  regularization: { bg: "#fff1f2", border: "#fecdd3", text: "#9f1239" },
  transformation: { bg: "#fffbeb", border: "#fde68a", text: "#92400e" },
};

export function LayerPalette() {
  const addLayer = useHeadEditorStore((s) => s.addLayer);
  const categories = getOrderedCategories();

  return (
    <div className="he-palette" role="toolbar" aria-label="Add layers">
      <p className="he-palette-title">Add Layer</p>
      {categories.map((category) => {
        const layersInCategory = Object.entries(headLayerDefinitions).filter(
          ([, def]) => def.metadata.category === category.key,
        );
        if (layersInCategory.length === 0) return null;

        const colors = PALETTE_COLORS[category.key] ?? PALETTE_COLORS.core;

        return (
          <div key={category.key} className="he-palette-group">
            <span
              className="he-palette-category"
              style={{ color: colors.text }}
            >
              {category.icon} {category.label}
            </span>
            <div className="he-palette-items">
              {layersInCategory.map(([type, def]) => (
                <button
                  key={type}
                  className="he-palette-btn"
                  onClick={() => addLayer(type)}
                  title={def.metadata.description}
                  style={{
                    background: colors.bg,
                    borderColor: colors.border,
                    color: colors.text,
                  }}
                >
                  <Plus size={12} />
                  <span className="he-palette-icon">{def.metadata.icon}</span>
                  {type}
                </button>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}
