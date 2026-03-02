/**
 * Head Editor Store — Zustand state management for the sequential head editor.
 *
 * Adapted from BlockDL's flow-store.ts, simplified for sequential (list-based)
 * editing instead of DAG-based graph editing:
 * - No React Flow nodes/edges — just a list of HeadLayerInstance
 * - No topological sort — layers are always in order
 * - Undo/redo via snapshot history
 * - Live shape validation via computeHeadShapes
 */
import { create } from "zustand";
import type { HeadConfig, HeadLayerInstance, ShapeResult } from "../types";
import { getDefaultParams } from "../definitions/parameters";
import { computeHeadShapes } from "../engine/shape-computation";
import { createDefaultHeadConfig } from "../engine/default-config";

const MAX_HISTORY_SIZE = 20;

interface HeadEditorState {
  /** The current layer stack (excluding auto-appended softmax output) */
  layers: HeadLayerInstance[];

  /** Shape results per layer (computed reactively) */
  shapes: ShapeResult[];

  /** Whether the current config has shape errors */
  isValid: boolean;

  /** Backbone output shape — set when the trainer loads */
  backboneOutputShape: number[];

  /** Number of classes — set by the training UI */
  numClasses: number;

  /** Undo/redo history */
  history: HeadLayerInstance[][];
  historyIndex: number;

  // --- Actions ---

  /** Replace the entire layer list (used for reset / load) */
  setLayers: (layers: HeadLayerInstance[]) => void;

  /** Set backbone output shape (from truncated model) */
  setBackboneOutputShape: (shape: number[]) => void;

  /** Set number of classes */
  setNumClasses: (n: number) => void;

  /** Add a new layer at a given position (default: end) */
  addLayer: (type: string, index?: number) => void;

  /** Remove a layer by ID */
  removeLayer: (id: string) => void;

  /** Move a layer from one index to another */
  moveLayer: (fromIndex: number, toIndex: number) => void;

  /** Update a single parameter on a layer */
  updateLayerParam: (
    id: string,
    key: string,
    value: string | number | boolean,
  ) => void;

  /** Reset to default head config */
  resetToDefault: (denseUnits?: number) => void;

  /** Get the current HeadConfig (for passing to trainClassifier) */
  getConfig: () => HeadConfig;

  /** Undo / redo */
  undo: () => void;
  redo: () => void;
  canUndo: () => boolean;
  canRedo: () => boolean;
}

let nextLayerId = 1;

const generateLayerId = (type: string): string => {
  const id = `${type.toLowerCase()}-${nextLayerId}`;
  nextLayerId += 1;
  return id;
};

const recomputeShapes = (
  layers: HeadLayerInstance[],
  backboneOutputShape: number[],
): { shapes: ShapeResult[]; isValid: boolean } => {
  if (backboneOutputShape.length === 0) {
    return { shapes: [], isValid: true };
  }
  const result = computeHeadShapes(layers, backboneOutputShape);
  return { shapes: result.shapes, isValid: result.isValid };
};

const defaultConfig = createDefaultHeadConfig();

export const useHeadEditorStore = create<HeadEditorState>((set, get) => ({
  layers: defaultConfig.layers.map((layer) => ({
    ...layer,
    id: generateLayerId(layer.type),
  })),
  shapes: [],
  isValid: true,
  backboneOutputShape: [],
  numClasses: 2,
  history: [],
  historyIndex: -1,

  setLayers: (layers) => {
    const { backboneOutputShape, layers: prev, history, historyIndex } = get();
    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(prev));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(layers, backboneOutputShape);
    set({
      layers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  setBackboneOutputShape: (shape) => {
    const { layers } = get();
    const { shapes, isValid } = recomputeShapes(layers, shape);
    set({ backboneOutputShape: shape, shapes, isValid });
  },

  setNumClasses: (n) => set({ numClasses: n }),

  addLayer: (type, index) => {
    const { layers, backboneOutputShape, history, historyIndex } = get();
    const params = getDefaultParams(type) as Record<
      string,
      string | number | boolean
    >;
    const newLayer: HeadLayerInstance = {
      id: generateLayerId(type),
      type,
      params,
    };

    const newLayers = [...layers];
    const insertAt = index ?? newLayers.length;
    newLayers.splice(insertAt, 0, newLayer);

    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(layers));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(newLayers, backboneOutputShape);
    set({
      layers: newLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  removeLayer: (id) => {
    const { layers, backboneOutputShape, history, historyIndex } = get();
    const newLayers = layers.filter((layer) => layer.id !== id);

    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(layers));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(newLayers, backboneOutputShape);
    set({
      layers: newLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  moveLayer: (fromIndex, toIndex) => {
    const { layers, backboneOutputShape, history, historyIndex } = get();
    if (fromIndex === toIndex) return;
    if (fromIndex < 0 || fromIndex >= layers.length) return;
    if (toIndex < 0 || toIndex >= layers.length) return;

    const newLayers = [...layers];
    const [moved] = newLayers.splice(fromIndex, 1);
    newLayers.splice(toIndex, 0, moved);

    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(layers));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(newLayers, backboneOutputShape);
    set({
      layers: newLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  updateLayerParam: (id, key, value) => {
    const { layers, backboneOutputShape, history, historyIndex } = get();
    const newLayers = layers.map((layer) =>
      layer.id === id
        ? { ...layer, params: { ...layer.params, [key]: value } }
        : layer,
    );

    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(layers));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(newLayers, backboneOutputShape);
    set({
      layers: newLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  resetToDefault: (denseUnits) => {
    const { layers, backboneOutputShape, history, historyIndex } = get();
    const config = createDefaultHeadConfig(denseUnits);
    const newLayers = config.layers.map((layer) => ({
      ...layer,
      id: generateLayerId(layer.type),
    }));

    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(structuredClone(layers));
    if (newHistory.length > MAX_HISTORY_SIZE) newHistory.shift();

    const { shapes, isValid } = recomputeShapes(newLayers, backboneOutputShape);
    set({
      layers: newLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: newHistory.length - 1,
    });
  },

  getConfig: () => ({ layers: get().layers }),

  undo: () => {
    const { history, historyIndex, backboneOutputShape, layers } = get();
    if (historyIndex < 0) return;

    const prevLayers = structuredClone(history[historyIndex]);
    // Save current state for redo
    const newHistory = [...history];
    // If we're at the latest history entry, push current state so redo works
    if (historyIndex === history.length - 1) {
      newHistory.push(structuredClone(layers));
    }

    const { shapes, isValid } = recomputeShapes(
      prevLayers,
      backboneOutputShape,
    );
    set({
      layers: prevLayers,
      shapes,
      isValid,
      history: newHistory,
      historyIndex: historyIndex - 1,
    });
  },

  redo: () => {
    const { history, historyIndex, backboneOutputShape } = get();
    if (historyIndex >= history.length - 1) return;

    const nextLayers = structuredClone(history[historyIndex + 1]);
    const { shapes, isValid } = recomputeShapes(
      nextLayers,
      backboneOutputShape,
    );
    set({
      layers: nextLayers,
      shapes,
      isValid,
      historyIndex: historyIndex + 1,
    });
  },

  canUndo: () => get().historyIndex >= 0,
  canRedo: () => get().historyIndex < get().history.length - 1,
}));
