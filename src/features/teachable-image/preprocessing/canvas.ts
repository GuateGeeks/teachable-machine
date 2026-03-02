type Drawable =
  | HTMLImageElement
  | HTMLCanvasElement
  | HTMLVideoElement
  | ImageBitmap;

const createCanvas = () => document.createElement("canvas");

const get2dContext = (canvas: HTMLCanvasElement) => {
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is not available");
  }
  return context;
};

export const resize = (
  image: Drawable,
  scale: number,
  canvas: HTMLCanvasElement = createCanvas(),
) => {
  canvas.width = image.width * scale;
  canvas.height = image.height * scale;
  const context = get2dContext(canvas);

  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
};

export const resizeMaxTo = (
  image: Drawable,
  maxSize: number,
  canvas: HTMLCanvasElement = createCanvas(),
) => {
  const max = Math.max(image.width, image.height);
  return resize(image, maxSize / max, canvas);
};

export const resizeMinTo = (
  image: Drawable,
  minSize: number,
  canvas: HTMLCanvasElement = createCanvas(),
) => {
  const min = Math.min(image.width, image.height);
  return resize(image, minSize / min, canvas);
};

export const cropTo = (
  image: Drawable,
  size: number,
  flipped = false,
  canvas: HTMLCanvasElement = createCanvas(),
) => {
  let width = image.width;
  let height = image.height;

  if (image instanceof HTMLVideoElement) {
    width = image.videoWidth;
    height = image.videoHeight;
  }

  const min = Math.min(width, height);
  const scale = size / min;
  const scaledWidth = Math.ceil(width * scale);
  const scaledHeight = Math.ceil(height * scale);
  const offsetX = scaledWidth - size;
  const offsetY = scaledHeight - size;

  canvas.width = size;
  canvas.height = size;
  const context = get2dContext(canvas);
  context.drawImage(
    image,
    Math.floor(offsetX / 2) * -1,
    Math.floor(offsetY / 2) * -1,
    scaledWidth,
    scaledHeight,
  );

  if (flipped) {
    context.save();
    context.scale(-1, 1);
    context.drawImage(canvas, size * -1, 0);
    context.restore();
  }

  return canvas;
};
