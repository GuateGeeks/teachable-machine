export interface Metadata {
  tfjsVersion: string;
  tmVersion?: string;
  packageVersion: string;
  packageName: string;
  modelName?: string;
  timeStamp?: string;
  labels: string[];
  userMetadata?: Record<string, unknown>;
  grayscale?: boolean;
  imageSize?: number;
}

export interface ModelOptions {
  version?: number;
  checkpointUrl?: string;
  alpha?: number;
  trainingLayer?: string;
}
