import { cropTo } from "../preprocessing";

const defaultVideoOptions: MediaTrackConstraints = {
  facingMode: "user",
  frameRate: 24,
};

const fillConstraints = (options: Partial<MediaTrackConstraints>) => {
  return {
    ...defaultVideoOptions,
    ...options,
  } as MediaTrackConstraints;
};

export class Webcam {
  public flip: boolean;
  public width: number;
  public height: number;
  public webcam?: HTMLVideoElement;
  public canvas?: HTMLCanvasElement;

  constructor(width = 400, height = 400, flip = false) {
    this.width = width;
    this.height = height;
    this.flip = flip;
  }

  public getWebcam = (options: MediaTrackConstraints = {}) => {
    if (!window.navigator.mediaDevices?.getUserMedia) {
      return Promise.reject(
        "Your browser does not support WebRTC. Please try another one.",
      );
    }

    const videoOptions = fillConstraints({ ...options, width: 640 });

    const video = document.createElement("video");
    return window.navigator.mediaDevices
      .getUserMedia({ video: videoOptions })
      .then(
        (mediaStream) => {
          video.srcObject = mediaStream;

          video.addEventListener("loadedmetadata", () => {
            const { videoWidth, videoHeight } = video;
            video.width = videoWidth;
            video.height = videoHeight;
          });

          return video;
        },
        () =>
          Promise.reject(
            "Could not open your camera. You may have denied access.",
          ),
      );
  };

  public setup = async (options: MediaTrackConstraints = {}) => {
    if (!this.webcam) {
      this.webcam = await this.getWebcam(options);

      if (!this.canvas) {
        this.canvas = document.createElement("canvas");
        this.canvas.width = this.width;
        this.canvas.height = this.height;
      }
    }
  };

  public play = () => {
    if (!this.webcam) {
      return Promise.reject("Webcam has not been initialized");
    }
    return this.webcam.play();
  };

  public pause = () => {
    this.webcam?.pause();
  };

  public stop = () => {
    if (this.webcam) {
      this.stopStreamedVideo(this.webcam);
    }
  };

  public update = () => {
    this.renderCameraToCanvas();
  };

  public stopStreamedVideo = (videoElement: HTMLVideoElement) => {
    const stream = videoElement.srcObject as MediaStream | null;
    if (!stream) return;
    const tracks = stream.getTracks();

    tracks.forEach((track) => {
      track.stop();
    });

    videoElement.srcObject = null;
  };

  public renderCameraToCanvas = () => {
    if (this.canvas && this.webcam) {
      const context = this.canvas.getContext("2d");
      if (!context) return;

      if (this.webcam.videoWidth !== 0) {
        const croppedCanvas = cropTo(this.webcam, this.width, this.flip);
        context.drawImage(croppedCanvas, 0, 0);
      }
    }
  };
}
