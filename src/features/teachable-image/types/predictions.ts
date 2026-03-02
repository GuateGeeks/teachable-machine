export interface Prediction {
  className: string;
  probability: number;
}

export type ClassifierInputSource =
  | HTMLImageElement
  | HTMLCanvasElement
  | HTMLVideoElement
  | ImageBitmap;

export interface TrainingParameters {
  denseUnits: number;
  epochs: number;
  learningRate: number;
  batchSize: number;
}
