import { useEffect, useMemo, useRef, useState } from "react";
import type {
  ModelOptions,
  TrainingParameters,
} from "./features/teachable-image";
import {
  Webcam,
  createTeachable,
  trainingDefinition,
} from "./features/teachable-image";
import type { HeadConfig } from "./features/head-editor";
import { HeadEditor, useHeadEditorStore } from "./features/head-editor";
import "./App.css";

const BACKBONE_OPTIONS: ModelOptions = { version: 2, alpha: 0.35 };

const defaultTrainingParams = (): TrainingParameters => ({
  epochs: (trainingDefinition.parameters.find((param) => param.key === "epochs")
    ?.default ?? 50) as number,
  batchSize: (trainingDefinition.parameters.find(
    (param) => param.key === "batchSize",
  )?.default ?? 16) as number,
  learningRate: (trainingDefinition.parameters.find(
    (param) => param.key === "learningRate",
  )?.default ?? 0.001) as number,
  denseUnits: (trainingDefinition.parameters.find(
    (param) => param.key === "denseUnits",
  )?.default ?? 100) as number,
});

function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const webcamRef = useRef<Webcam | null>(null);
  const animationRef = useRef<number | null>(null);
  const predictionRef = useRef<number | null>(null);
  const predictionInFlightRef = useRef(false);
  const predictionActiveRef = useRef(false);
  const teachableRef = useRef<{
    addExample: (
      classIndex: number,
      sample: HTMLCanvasElement,
    ) => Promise<void>;
    predictTopK: (
      image: HTMLCanvasElement,
      maxPredictions?: number,
      flipped?: boolean,
    ) => Promise<{ className: string; probability: number }[]>;
    train: (
      params: TrainingParameters,
      callbacks?: Record<string, unknown>,
      headConfig?: HeadConfig,
    ) => Promise<unknown>;
    stopTraining: () => Promise<void>;
    dispose: () => void;
    setLabel: (index: number, label: string) => void;
    setLabels: (labels: string[]) => void;
    getLabels: () => string[];
    prepareDataset: () => void;
    backboneOutputShape: number[];
    numClasses: number;
  } | null>(null);

  const [webcamStatus, setWebcamStatus] = useState<
    "idle" | "starting" | "ready" | "error"
  >("idle");
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const [trainerStatus, setTrainerStatus] = useState<
    "idle" | "loading" | "ready" | "training" | "error"
  >("idle");
  const [trainerError, setTrainerError] = useState<string | null>(null);

  const [labels, setLabels] = useState<string[]>(["Class A", "Class B"]);
  const [examples, setExamples] = useState<number[]>([0, 0]);
  const [exampleStatuses, setExampleStatuses] = useState<("idle" | "adding")[]>(
    ["idle", "idle"],
  );
  const [exampleMessage, setExampleMessage] = useState<string | null>(null);
  const [predictions, setPredictions] = useState<
    { className: string; probability: number }[]
  >([]);
  const [predictionStatus, setPredictionStatus] = useState<string | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [trainingParams, setTrainingParams] = useState<TrainingParameters>(
    defaultTrainingParams(),
  );
  const [trainingMessage, setTrainingMessage] = useState<string | null>(null);
  const [showHeadEditor, setShowHeadEditor] = useState(false);

  const totalSamples = useMemo(
    () => examples.reduce((total, value) => total + value, 0),
    [examples],
  );

  const stopPredictions = (message?: string) => {
    const wasActive = predictionActiveRef.current || predictionRef.current;
    predictionActiveRef.current = false;
    setIsPredicting(false);
    if (predictionRef.current) {
      cancelAnimationFrame(predictionRef.current);
      predictionRef.current = null;
    }
    if (message) {
      setPredictionStatus(message);
      return;
    }
    if (wasActive) {
      setPredictionStatus("Predictions paused");
    }
  };

  const stopWebcam = () => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
    stopPredictions();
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

  const loadTrainer = async () => {
    if (trainerStatus === "loading" || trainerStatus === "ready") return;
    setTrainerStatus("loading");
    setTrainerError(null);
    setTrainingMessage(null);

    try {
      const teachable = await createTeachable({ labels }, BACKBONE_OPTIONS);
      teachableRef.current = teachable;
      setExamples(labels.map(() => 0));
      setTrainerStatus("ready");

      // Sync backbone shape to head editor store
      const { setBackboneOutputShape, setNumClasses } =
        useHeadEditorStore.getState();
      setBackboneOutputShape(teachable.backboneOutputShape);
      setNumClasses(labels.length);
    } catch (error) {
      setTrainerStatus("error");
      setTrainerError(
        error instanceof Error ? error.message : "Failed to load trainer",
      );
    }
  };

  const unloadTrainer = () => {
    stopPredictions();
    teachableRef.current?.dispose();
    teachableRef.current = null;
    setTrainerStatus("idle");
    setTrainingMessage(null);
  };

  const updateLabel = (index: number, value: string) => {
    const next = labels.map((label, labelIndex) =>
      labelIndex === index ? value : label,
    );
    setLabels(next);
    teachableRef.current?.setLabel(index, value);
  };

  const addLabel = () => {
    const next = [...labels, `Class ${labels.length + 1}`];
    setLabels(next);
    setExamples((prev) => [...prev, 0]);
    setExampleStatuses((prev) => [...prev, "idle"]);
    teachableRef.current?.setLabels(next);
    useHeadEditorStore.getState().setNumClasses(next.length);
  };

  const resetExamples = () => {
    teachableRef.current?.prepareDataset();
    setExamples(labels.map(() => 0));
    setTrainingMessage("Dataset cleared");
    setExampleMessage("Dataset cleared");
  };

  const addExample = async (classIndex: number) => {
    if (!webcamRef.current?.canvas) {
      setExampleMessage("Start the webcam before adding examples");
      return;
    }
    if (!teachableRef.current) {
      setExampleMessage("Load the trainer before adding examples");
      return;
    }

    setExampleMessage(`Capturing example for ${labels[classIndex]}...`);
    setExampleStatuses((prev) =>
      prev.map((status, index) => (index === classIndex ? "adding" : status)),
    );

    try {
      await teachableRef.current.addExample(
        classIndex,
        webcamRef.current.canvas,
      );
      setExamples((prev) =>
        prev.map((value, index) => (index === classIndex ? value + 1 : value)),
      );
      setExampleMessage(`Added example to ${labels[classIndex]}`);
    } catch (error) {
      setExampleMessage(
        error instanceof Error ? error.message : "Failed to add example",
      );
    } finally {
      setExampleStatuses((prev) =>
        prev.map((status, index) => (index === classIndex ? "idle" : status)),
      );
    }
  };

  const runTraining = async () => {
    if (!teachableRef.current) {
      setTrainingMessage("Load the trainer before training");
      return;
    }
    setTrainerStatus("training");
    setTrainingMessage("Training in progress...");

    try {
      // Get head config from the editor store
      const headConfig = useHeadEditorStore.getState().getConfig();
      await teachableRef.current.train(trainingParams, {}, headConfig);
      setTrainerStatus("ready");
      setTrainingMessage("Training complete");
    } catch (error) {
      setTrainerStatus("error");
      setTrainerError(
        error instanceof Error ? error.message : "Training failed",
      );
    }
  };

  const stopTraining = async () => {
    if (!teachableRef.current) return;
    await teachableRef.current.stopTraining();
    setTrainerStatus("ready");
    setTrainingMessage("Training stopped");
  };

  const runPredictionLoop = () => {
    if (predictionActiveRef.current) return;
    if (!teachableRef.current) {
      setPredictionStatus("Train a model before running predictions");
      return;
    }
    if (!webcamRef.current?.canvas) {
      setPredictionStatus("Start the webcam before predicting");
      return;
    }

    predictionActiveRef.current = true;
    setIsPredicting(true);
    setPredictionStatus("Running live predictions...");

    const predictFrame = async () => {
      if (!predictionActiveRef.current) return;
      if (!teachableRef.current || !webcamRef.current?.canvas) {
        stopPredictions("Prediction stopped (missing trainer or webcam)");
        return;
      }

      if (predictionInFlightRef.current) {
        predictionRef.current = requestAnimationFrame(predictFrame);
        return;
      }

      predictionInFlightRef.current = true;
      try {
        const results = await teachableRef.current.predictTopK(
          webcamRef.current.canvas,
          3,
        );
        setPredictions(results);
      } catch (error) {
        stopPredictions(
          error instanceof Error ? error.message : "Prediction failed",
        );
        return;
      } finally {
        predictionInFlightRef.current = false;
      }

      predictionRef.current = requestAnimationFrame(predictFrame);
    };

    predictionRef.current = requestAnimationFrame(predictFrame);
  };

  useEffect(() => {
    setExampleStatuses((prev) =>
      labels.map((_, index) => prev[index] ?? "idle"),
    );
  }, [labels]);

  useEffect(() => {
    return () => {
      stopWebcam();
      unloadTrainer();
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
            pipeline and training flow.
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
              <span>Trainer</span>
              <strong>{trainerStatus}</strong>
              {trainerError && <em>{trainerError}</em>}
            </div>
            <div className="status-card">
              <span>Total Samples</span>
              <strong>{totalSamples}</strong>
              {trainingMessage && <em>{trainingMessage}</em>}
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
            <button className="secondary" onClick={loadTrainer}>
              {trainerStatus === "ready" || trainerStatus === "training"
                ? "Trainer ready"
                : "Load trainer"}
            </button>
            <button className="ghost" onClick={unloadTrainer}>
              Unload trainer
            </button>
          </div>
        </div>
      </header>

      <section className="grid">
        <article>
          <h2>Label setup</h2>
          <div className="label-list">
            {labels.map((label, index) => (
              <div className="label-row" key={`${label}-${index}`}>
                <input
                  value={label}
                  onChange={(event) => updateLabel(index, event.target.value)}
                  aria-label={`Label ${index + 1}`}
                />
                <button
                  className="ghost"
                  onClick={() => addExample(index)}
                  disabled={exampleStatuses[index] === "adding"}
                >
                  {exampleStatuses[index] === "adding"
                    ? "Adding..."
                    : `Add example (${examples[index]})`}
                </button>
              </div>
            ))}
          </div>
          {exampleMessage && <p className="lead">{exampleMessage}</p>}
          <div className="label-actions">
            <button className="secondary" onClick={addLabel}>
              Add class
            </button>
            <button className="ghost" onClick={resetExamples}>
              Reset dataset
            </button>
          </div>
        </article>
        <article>
          <h2>Training</h2>
          <div className="training-grid">
            <label>
              Epochs
              <input
                type="number"
                min={1}
                value={trainingParams.epochs}
                onChange={(event) =>
                  setTrainingParams((prev) => ({
                    ...prev,
                    epochs: Number(event.target.value),
                  }))
                }
              />
            </label>
            <label>
              Batch size
              <input
                type="number"
                min={1}
                value={trainingParams.batchSize}
                onChange={(event) =>
                  setTrainingParams((prev) => ({
                    ...prev,
                    batchSize: Number(event.target.value),
                  }))
                }
              />
            </label>
            <label>
              Learning rate
              <input
                type="number"
                step="0.0001"
                value={trainingParams.learningRate}
                onChange={(event) =>
                  setTrainingParams((prev) => ({
                    ...prev,
                    learningRate: Number(event.target.value),
                  }))
                }
              />
            </label>
            <label>
              Dense units
              <input
                type="number"
                min={1}
                value={trainingParams.denseUnits}
                onChange={(event) =>
                  setTrainingParams((prev) => ({
                    ...prev,
                    denseUnits: Number(event.target.value),
                  }))
                }
              />
            </label>
          </div>
          <div className="label-actions">
            <button className="primary" onClick={runTraining}>
              Train model
            </button>
            <button className="ghost" onClick={stopTraining}>
              Stop training
            </button>
          </div>
        </article>
        <article>
          <h2>Live predictions</h2>
          <p className="lead">
            Run a quick prediction against the current webcam frame.
          </p>
          <div className="label-actions">
            <button
              className="secondary"
              onClick={runPredictionLoop}
              disabled={isPredicting}
            >
              {isPredicting ? "Running..." : "Run live predictions"}
            </button>
            <button className="ghost" onClick={() => stopPredictions()}>
              Stop predictions
            </button>
          </div>
          {predictionStatus && <p className="lead">{predictionStatus}</p>}
          <div className="prediction-list" aria-live="polite">
            {predictions.length === 0 ? (
              <span>No predictions yet.</span>
            ) : (
              predictions.map((prediction) => (
                <div className="prediction-row" key={prediction.className}>
                  <strong>{prediction.className}</strong>
                  <span>{(prediction.probability * 100).toFixed(1)}%</span>
                </div>
              ))
            )}
          </div>
        </article>
      </section>

      <section className="head-editor-section">
        <button
          className="ghost head-editor-toggle"
          onClick={() => setShowHeadEditor(!showHeadEditor)}
          aria-expanded={showHeadEditor}
        >
          {showHeadEditor ? "Hide" : "Show"} Advanced: Classifier Head Editor
        </button>
        {showHeadEditor && <HeadEditor />}
      </section>
    </div>
  );
}

export default App;
