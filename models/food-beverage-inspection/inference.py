#!/usr/bin/env python3
"""OpenVINO inference CLI for the Klyff food and beverage defect detector."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import openvino as ov
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "artifacts" / "model.xml"
DEFAULT_METADATA = ROOT / "artifacts" / "metadata.yaml"
DEFAULT_CONFIDENCE = 0.45
DEFAULT_IOU = 0.50


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]


def load_labels(metadata_path: Path) -> list[str]:
    """Load ordered class labels from the Ultralytics metadata YAML."""
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    names = metadata.get("names")
    if not isinstance(names, dict):
        raise ValueError(f"Expected a class-name mapping in {metadata_path}")
    labels = [str(names[index]) for index in sorted(names)]
    if list(sorted(names)) != list(range(len(labels))):
        raise ValueError("Class IDs must be consecutive and start at zero")
    return labels


def letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize with aspect ratio preserved and pad with 114 to match IR metadata."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_width, pad_height = size - resized_width, size - resized_height
    left, top = pad_width // 2, pad_height // 2
    right, bottom = pad_width - left, pad_height - top
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    # OpenCV reads BGR; IR model_info specifies reverse_input_channels=YES and scale_values=255.
    tensor = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)[None] / 255.0
    return tensor, scale, (left, top)


def box_iou(one: np.ndarray, many: np.ndarray) -> np.ndarray:
    top_left = np.maximum(one[:2], many[:, :2])
    bottom_right = np.minimum(one[2:], many[:, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
    one_area = np.prod(np.maximum(one[2:] - one[:2], 0))
    many_area = np.prod(np.maximum(many[:, 2:] - many[:, :2], 0), axis=1)
    return intersection / np.maximum(one_area + many_area - intersection, 1e-9)


def class_aware_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float
) -> list[int]:
    kept: list[int] = []
    for class_id in np.unique(class_ids):
        candidates = np.flatnonzero(class_ids == class_id)
        order = candidates[np.argsort(scores[candidates])[::-1]]
        while order.size:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break
            remaining = order[1:]
            order = remaining[box_iou(boxes[current], boxes[remaining]) <= iou_threshold]
    return sorted(kept, key=lambda index: float(scores[index]), reverse=True)


def decode(
    output: np.ndarray,
    labels: Sequence[str],
    image_shape: tuple[int, int],
    scale: float,
    padding: tuple[int, int],
    confidence_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    """Decode [1, 4 + num_classes, 8400] YOLO output into source-image boxes."""
    predictions = np.squeeze(output, axis=0).T
    expected_width = 4 + len(labels)
    if predictions.shape[1] != expected_width:
        raise ValueError(
            f"Expected {expected_width} output channels, got {predictions.shape[1]}"
        )

    class_scores = predictions[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    selected = scores >= confidence_threshold
    xywh, scores, class_ids = predictions[selected, :4], scores[selected], class_ids[selected]
    if xywh.size == 0:
        return []

    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - padding[0]) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - padding[1]) / scale
    height, width = image_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)

    kept = class_aware_nms(boxes, scores, class_ids, iou_threshold)
    return [
        Detection(
            class_id=int(class_ids[index]),
            label=labels[int(class_ids[index])],
            confidence=float(scores[index]),
            box_xyxy=tuple(float(value) for value in boxes[index]),
        )
        for index in kept
    ]


class FoodBeverageDetector:
    """OpenVINO wrapper for food_beverage_detection."""

    def __init__(self, model_path: Path, metadata_path: Path, device: str = "CPU") -> None:
        self.labels = load_labels(metadata_path)
        core = ov.Core()
        model = core.read_model(model=model_path)
        if tuple(model.input(0).shape) != (1, 3, 640, 640):
            raise ValueError(f"Unsupported input shape: {model.input(0).shape}")
        self.compiled_model = core.compile_model(model=model, device_name=device)
        self.output = self.compiled_model.output(0)

    def predict(
        self,
        image: np.ndarray,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
    ) -> list[Detection]:
        tensor, scale, padding = letterbox(image)
        result = self.compiled_model([tensor])[self.output]
        return decode(result, self.labels, image.shape[:2], scale, padding, confidence, iou)


def annotate(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    rendered = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection.box_xyxy)
        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 200, 255), 2)
        text = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(rendered, text, (x1, max(y1 - 7, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
    return rendered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--device", default="CPU", help="OpenVINO device, e.g. CPU, GPU, AUTO")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--output", type=Path, help="Optional annotated-image path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1:
        raise SystemExit("--confidence and --iou must be between 0 and 1")
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    detector = FoodBeverageDetector(args.model, args.metadata, args.device)
    detections = detector.predict(image, args.confidence, args.iou)
    print(json.dumps([asdict(detection) for detection in detections], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), annotate(image, detections)):
            raise SystemExit(f"Could not write output image: {args.output}")


if __name__ == "__main__":
    main()
