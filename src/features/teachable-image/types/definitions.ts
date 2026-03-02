export type ParameterType = "number" | "text" | "select" | "boolean";

export interface SelectOption {
  value: string;
  label: string;
  description?: string;
}

export interface ParameterDefinition {
  key: string;
  type: ParameterType;
  label: string;
  description?: string;
  default?: string | number | boolean;
  validation?: {
    min?: number;
    max?: number;
    required?: boolean;
    pattern?: string;
  };
  options?: SelectOption[];
  conditional?: {
    showWhen?: Record<string, string | string[]>;
  };
  ui?: {
    tooltip?: string;
    group?: string;
    order?: number;
  };
}

export interface BackboneDefinition {
  id: string;
  metadata: {
    label: string;
    description?: string;
  };
  parameters: ParameterDefinition[];
  resolveCheckpointUrl: (alpha: number) => string;
  trainingLayerName: string;
  postTruncation: "flatten" | "globalAveragePooling2d";
  inputSize: number;
  defaultAlpha: number;
}

export interface TrainingDefinition {
  parameters: ParameterDefinition[];
  validationFraction: number;
  headArchitecture: "two_layer_dense";
}

export interface PreprocessingDefinition {
  imageSize: number;
  normalization: {
    divisor: number;
    offset: number;
  };
}
