"""
Inference integration scaffold for Klyff Plastic Injection-Molding Inspection.

This file is intentionally not executable yet: model architecture, runtime,
input preprocessing, and output schema have not been verified. Replace the
TODOs with a tested implementation before publishing a runnable example.
"""

from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def preprocess(image):
    # TODO: implement exact production preprocessing from the training/inference code.
    raise NotImplementedError("Document and implement verified preprocessing")


def load_model():
    # TODO: load with the confirmed runtime (do not guess from the extension).
    # Examples may include ONNX Runtime, OpenVINO, or an approved framework.
    raise NotImplementedError("Confirm framework, artifact, and runtime")


def predict(image):
    model = load_model()
    tensor = preprocess(image)
    # TODO: execute inference and apply the documented postprocessing.
    raise NotImplementedError("Implement verified output decoding")


if __name__ == "__main__":
    raise SystemExit(
        "Inference example is a scaffold. Complete the TODOs using the verified "
        "technical specification before use."
    )
