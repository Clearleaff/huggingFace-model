#!/usr/bin/env python3
"""Reproduce detection metrics for the eight exposed classes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))
from inference import MetalSurfaceDetector, box_iou  # noqa: E402

ORIGINAL_TO_OUTPUT = {2: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 16: 6, 21: 7}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_ground_truth(label_path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    ground_truth = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed YOLO label at {label_path}:{line_number}")
        original_id = int(fields[0])
        if original_id not in ORIGINAL_TO_OUTPUT:
            continue
        center_x, center_y, box_width, box_height = map(float, fields[1:])
        box = np.array(
            [
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            ],
            dtype=np.float32,
        )
        ground_truth.append((ORIGINAL_TO_OUTPUT[original_id], box))
    return ground_truth


def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated AP."""
    if recalls.size == 0:
        return 0.0
    precision_envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    return float(
        np.mean(
            [
                precision_envelope[recalls >= recall].max(initial=0.0)
                for recall in np.linspace(0.0, 1.0, 101)
            ]
        )
    )


def score_class(
    predictions: list[tuple[str, float, np.ndarray]],
    ground_truth: dict[str, list[np.ndarray]],
    iou_threshold: float,
) -> tuple[float, int, int]:
    total_ground_truth = sum(len(boxes) for boxes in ground_truth.values())
    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in ground_truth.items()}
    true_positives = np.zeros(len(predictions), dtype=np.float32)
    false_positives = np.zeros(len(predictions), dtype=np.float32)

    for index, (image_id, _score, predicted_box) in enumerate(
        sorted(predictions, key=lambda item: item[1], reverse=True)
    ):
        boxes = ground_truth.get(image_id, [])
        if not boxes:
            false_positives[index] = 1
            continue
        ious = box_iou(predicted_box, np.asarray(boxes))
        best = int(ious.argmax())
        if ious[best] >= iou_threshold and not matched[image_id][best]:
            matched[image_id][best] = True
            true_positives[index] = 1
        else:
            false_positives[index] = 1

    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(false_positives)
    recalls = cumulative_tp / max(total_ground_truth, 1)
    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
    return average_precision(recalls, precisions), int(cumulative_tp[-1]) if len(cumulative_tp) else 0, total_ground_truth


def evaluate(args: argparse.Namespace) -> dict:
    image_dir = args.dataset / "images" / args.split
    label_dir = args.dataset / "labels" / args.split
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images found in {image_dir}")

    detector = MetalSurfaceDetector(args.model, args.metadata, args.device)
    predictions_by_class: dict[int, list[tuple[str, float, np.ndarray]]] = defaultdict(list)
    ground_truth_by_class: dict[int, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    inference_seconds = 0.0

    for index, image_path in enumerate(images, 1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read {image_path}")
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"Missing label file: {label_path}")
        image_id = image_path.name
        for class_id, box in load_ground_truth(label_path, image.shape[1], image.shape[0]):
            ground_truth_by_class[class_id][image_id].append(box)

        started = time.perf_counter()
        detections = detector.predict(image, confidence=args.prediction_floor, iou=args.nms_iou)
        inference_seconds += time.perf_counter() - started
        for detection in detections:
            predictions_by_class[detection.class_id].append(
                (image_id, detection.confidence, np.asarray(detection.box_xyxy, dtype=np.float32))
            )
        if index % 50 == 0 or index == len(images):
            print(f"Evaluated {index}/{len(images)} images", file=sys.stderr, flush=True)

    iou_thresholds = np.arange(0.50, 0.96, 0.05)
    per_class = {}
    all_aps = []
    ap50_values = []
    micro_tp = micro_fp = micro_gt = 0
    for class_id, label in enumerate(detector.labels):
        predictions = predictions_by_class[class_id]
        ground_truth = ground_truth_by_class[class_id]
        class_aps = []
        for threshold in iou_thresholds:
            ap, _, _ = score_class(predictions, ground_truth, float(threshold))
            class_aps.append(ap)
        ap50_values.append(class_aps[0])
        all_aps.extend(class_aps)

        operating_predictions = [item for item in predictions if item[1] >= args.operating_confidence]
        _, true_positives, ground_truth_count = score_class(operating_predictions, ground_truth, 0.50)
        micro_tp += true_positives
        micro_fp += len(operating_predictions) - true_positives
        micro_gt += ground_truth_count
        per_class[label] = {
            "ground_truth_instances": ground_truth_count,
            "predictions_at_operating_confidence": len(operating_predictions),
            "ap50": round(class_aps[0], 6),
            "ap50_95": round(float(np.mean(class_aps)), 6),
        }

    precision = micro_tp / max(micro_tp + micro_fp, 1)
    recall = micro_tp / max(micro_gt, 1)
    return {
        "model": "metal_surface_obj_v0.01",
        "runtime": "OpenVINO",
        "device": args.device,
        "dataset_snapshot": args.dataset.name,
        "split": args.split,
        "images": len(images),
        "evaluation_scope": "eight exposed model classes only",
        "prediction_floor_for_ap": args.prediction_floor,
        "nms_iou": args.nms_iou,
        "operating_point": {
            "confidence": args.operating_confidence,
            "matching_iou": 0.50,
            "micro_precision": round(precision, 6),
            "micro_recall": round(recall, 6),
            "true_positives": micro_tp,
            "false_positives": micro_fp,
            "false_negatives": micro_gt - micro_tp,
        },
        "map50": round(float(np.mean(ap50_values)), 6),
        "map50_95": round(float(np.mean(all_aps)), 6),
        "per_class": per_class,
        "timing": {
            "scope": "decode, preprocess, synchronous inference, and postprocess; excludes model compilation and image I/O",
            "total_seconds": round(inference_seconds, 4),
            "mean_milliseconds_per_image": round(inference_seconds * 1000 / len(images), 4),
        },
        "method": "101-point interpolated AP at IoU 0.50:0.05:0.95; one-to-one greedy matching per class and image",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="YOLO dataset root containing images/ and labels/")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", type=Path, default=MODEL_ROOT / "artifacts" / "model.xml")
    parser.add_argument("--metadata", type=Path, default=MODEL_ROOT / "artifacts" / "metadata.yaml")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--prediction-floor", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--operating-confidence", type=float, default=0.25)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate(args)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
