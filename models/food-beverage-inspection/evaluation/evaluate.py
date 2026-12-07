#!/usr/bin/env python3
"""Evaluate a YOLO detection checkpoint and save split metrics as JSON."""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import yaml


EVALUATION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALUATION_DIR.parent
PROJECT_ROOT = RESULTS_DIR.parent
DEFAULT_MODEL = RESULTS_DIR / "weights" / "best.pt"
DEFAULT_DATA = PROJECT_ROOT / "data.yaml"


def normalize_names(value: Any, source: str) -> dict[int, str]:
    if isinstance(value, list):
        names = {index: str(name) for index, name in enumerate(value)}
    elif isinstance(value, dict):
        try:
            names = {int(index): str(name) for index, name in value.items()}
        except (TypeError, ValueError) as error:
            raise ValueError(f"{source} class IDs must be integers.") from error
    else:
        raise ValueError(f"{source} must define class names as a list or mapping.")

    if not names or sorted(names) != list(range(len(names))):
        raise ValueError(f"{source} class IDs must be consecutive integers starting at 0.")
    return names


def load_dataset_names(data_path: Path) -> dict[int, str]:
    with data_path.open("r", encoding="utf-8") as file:
        data_config = yaml.safe_load(file)
    if not isinstance(data_config, dict) or "names" not in data_config:
        raise ValueError(f"{data_path} must contain a 'names' class mapping.")
    return normalize_names(data_config["names"], "Dataset")


def build_report(split: str, box_metrics: Any, names: dict[int, str]) -> dict[str, Any]:
    metric_indices = {
        int(class_id): index
        for index, class_id in enumerate(box_metrics.ap_class_index)
    }

    per_class = []
    for class_id, class_name in names.items():
        index = metric_indices.get(class_id)
        if index is None:
            precision = recall = ap50 = map50_95 = 0.0
        else:
            precision, recall, ap50, map50_95 = box_metrics.class_result(index)

        f1_denominator = precision + recall
        f1 = (
            2 * precision * recall / f1_denominator
            if f1_denominator
            else 0.0
        )
        per_class.append(
            {
                "Class": class_name,
                "Precision": float(precision),
                "Recall": float(recall),
                "F1 Score": float(f1),
                "mAP50": float(ap50),
                "mAP50-95": float(map50_95),
            }
        )

    precision = float(box_metrics.mp)
    recall = float(box_metrics.mr)
    f1_denominator = precision + recall
    return {
        "split": split,
        "overall": {
            "Precision": precision,
            "Recall": recall,
            "F1 Score": (
                2 * precision * recall / f1_denominator
                if f1_denominator
                else 0.0
            ),
            "mAP50": float(box_metrics.map50),
            "mAP75": float(box_metrics.map75),
            "mAP50-95": float(box_metrics.map),
        },
        "per_class": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO model on a split defined in a dataset YAML."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to YOLO weights.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to dataset YAML.")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size.")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold used during validation.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional Ultralytics device, e.g. '0' or 'cpu'.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (defaults to evaluation/<split>-metrics.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).expanduser()
    data_path = Path(args.data).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    dataset_names = load_dataset_names(data_path)

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    model_names = normalize_names(model.names, "Model")
    if model_names != dataset_names:
        raise ValueError(
            "Dataset class names/order do not match the model: "
            f"model={model_names}, dataset={dataset_names}"
        )

    validation_options = {
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "plots": False,
        "verbose": False,
    }
    if args.device is not None:
        validation_options["device"] = args.device

    with tempfile.TemporaryDirectory(prefix="food-beverage-yolo-eval-") as run_dir:
        validation_options["project"] = run_dir
        validation_options["name"] = "validation"
        validation = model.val(**validation_options)
    report = build_report(args.split, validation.box, dataset_names)
    output_path = (
        Path(args.output).expanduser()
        if args.output
        else EVALUATION_DIR / f"{args.split}-metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {args.split} metrics to {output_path}")


if __name__ == "__main__":
    main()
