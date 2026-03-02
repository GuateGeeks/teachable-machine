import * as tf from "@tensorflow/tfjs";
import type { Metadata } from "../types";
import { preprocessingDefinition } from "../definitions";

const PACKAGE_NAME = "@teachablemachine/image";
const PACKAGE_VERSION = "0.0.0";

const isMetadata = (value: unknown): value is Metadata => {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Metadata;
  return Array.isArray(candidate.labels);
};

export const fillMetadata = (data: Partial<Metadata>): Metadata => {
  return {
    tfjsVersion: data.tfjsVersion ?? tf.version.tfjs,
    tmVersion: data.tmVersion,
    packageVersion: data.packageVersion ?? PACKAGE_VERSION,
    packageName: data.packageName ?? PACKAGE_NAME,
    modelName: data.modelName ?? "untitled",
    timeStamp: data.timeStamp ?? new Date().toISOString(),
    labels: data.labels ?? [],
    userMetadata: data.userMetadata ?? {},
    grayscale: data.grayscale,
    imageSize: data.imageSize ?? preprocessingDefinition.imageSize,
  };
};

export const processMetadata = async (
  metadata: string | Metadata,
): Promise<Metadata> => {
  if (typeof metadata === "string") {
    const response = await fetch(metadata);
    const json = (await response.json()) as Metadata;
    return fillMetadata(json);
  }

  if (!isMetadata(metadata)) {
    throw new Error("Invalid Metadata provided");
  }

  return fillMetadata(metadata);
};
