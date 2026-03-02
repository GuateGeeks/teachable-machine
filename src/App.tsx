import { useEffect, useRef, useState } from "react";
import type { ModelOptions } from "./features/teachable-image";
import { Webcam, loadTruncatedBackbone } from "./features/teachable-image";
import "./App.css";

const BACKBONE_OPTIONS: ModelOptions = { version: 2, alpha: 0.35 };

function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const webcamRef = useRef<Webcam | null>(null);
  const animationRef = useRef<number | null>(null);
  const backboneRef = useRef<{ dispose: () => void } | null>(null);

  const [webcamStatus, setWebcamStatus] = useState<
    "idle" | "starting" | "ready" | "error"
  >("idle");
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const [backboneStatus, setBackboneStatus] = useState<
    "idle" | "loading" | "ready" | "error"
  >("idle");
  const [backboneError, setBackboneError] = useState<string | null>(null);

  const stopWebcam = () => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
    webcamRef.current?.stop();
    webcamRef.current = null;
    setWebcamStatus("idle");
  };

  const startWebcam = async () => {
    if (webcamStatus === "starting" || webcamStatus === "ready") return;
    setWebcamStatus("starting");
    setWebcamError(null);

    try {
      const webcam = new Webcam(320, 320, true);
      await webcam.setup();

      if (canvasRef.current) {
        webcam.canvas = canvasRef.current;
        webcam.canvas.width = webcam.width;
        webcam.canvas.height = webcam.height;
      }

      await webcam.play();
      webcamRef.current = webcam;

      const renderLoop = () => {
        webcam.update();
        animationRef.current = requestAnimationFrame(renderLoop);
      };
      renderLoop();

      setWebcamStatus("ready");
    } catch (error) {
      setWebcamStatus("error");
      setWebcamError(
        error instanceof Error ? error.message : "Failed to start webcam",
      );
    }
  };

  const loadBackbone = async () => {
    if (backboneStatus === "loading" || backboneStatus === "ready") return;
    setBackboneStatus("loading");
    setBackboneError(null);

    try {
      const { model } = await loadTruncatedBackbone(BACKBONE_OPTIONS);
      backboneRef.current = model;
      setBackboneStatus("ready");
    } catch (error) {
      setBackboneStatus("error");
      setBackboneError(
        error instanceof Error ? error.message : "Failed to load backbone",
      );
    }
  };

  const unloadBackbone = () => {
    backboneRef.current?.dispose();
    backboneRef.current = null;
    setBackboneStatus("idle");
  };

  useEffect(() => {
    return () => {
      stopWebcam();
      unloadBackbone();
    };
  }, []);

  return (
    <div className="app-shell">
      <header className="hero">
        <div className="hero-content">
          <p className="eyebrow">Teachable Image Engine</p>
          <h1>Definition-driven training, now wired in</h1>
          <p className="lead">
            This project now exposes the Teachable Machine facade API and core
            engine utilities. Use the controls below to verify the webcam
            pipeline and backbone loader.
          </p>
          <div className="hero-actions">
            <button className="primary" onClick={startWebcam}>
              {webcamStatus === "ready" ? "Webcam active" : "Start webcam"}
            </button>
            <button className="ghost" onClick={stopWebcam}>
              Stop webcam
            </button>
          </div>
          <div className="status-grid" aria-live="polite">
            <div className="status-card">
              <span>Webcam</span>
              <strong>{webcamStatus}</strong>
              {webcamError && <em>{webcamError}</em>}
            </div>
            <div className="status-card">
              <span>Backbone</span>
              <strong>{backboneStatus}</strong>
              {backboneError && <em>{backboneError}</em>}
            </div>
          </div>
        </div>
        <div className="hero-preview">
          <div className="preview-frame">
            <canvas ref={canvasRef} aria-label="Webcam preview" />
            {webcamStatus !== "ready" && (
              <div className="preview-overlay">
                <span>Webcam preview will appear here</span>
              </div>
            )}
          </div>
          <div className="preview-actions">
            <button className="secondary" onClick={loadBackbone}>
              {backboneStatus === "ready"
                ? "Backbone loaded"
                : "Load MobileNet V2"}
            </button>
            <button className="ghost" onClick={unloadBackbone}>
              Unload
            </button>
          </div>
        </div>
      </header>

      <section className="grid">
        <article>
          <h2>What’s ready</h2>
          <ul>
            <li>
              Definitions drive backbone, preprocessing, and training configs.
            </li>
            <li>
              Engine utilities handle backbone loading, prediction, and
              training.
            </li>
            <li>Facade classes mirror the original TM Image API surface.</li>
          </ul>
        </article>
        <article>
          <h2>Next steps</h2>
          <ol>
            <li>Wire the training UI (labels, examples, progress).</li>
            <li>Persist trained models and metadata.</li>
            <li>Extend with visualization and diagnostics.</li>
          </ol>
        </article>
      </section>
    </div>
  );
}

export default App;
