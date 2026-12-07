#!/usr/bin/env python3
"""Validate and upload one prepared model folder to Hugging Face Hub."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models"
REPOS = (
    "food-beverage-inspection",
    "metal-surface-inspection",
    "pcb-anomaly-detection",
    "plastic-injection-molding-inspection",
    "weld-porosity-detection",
)
REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CHECKSUMS.sha256",
    "inference.py",
    "requirements.txt",
    "artifacts/model.xml",
    "artifacts/model.bin",
    "artifacts/model_metadata.json",
)
ARTIFACT_CONFIG_FILES = ("artifacts/metadata.yaml", "artifacts/model-proc.json")
IGNORED_PATTERNS = ["__pycache__/**", "*.py[cod]", ".DS_Store", ".env", ".env.*"]
SECRET_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_checksums(folder: Path) -> None:
    manifest = folder / "CHECKSUMS.sha256"
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative_path = line.split(maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"Malformed checksum line {line_number}") from exc
        target = folder / relative_path.strip()
        if not target.is_file():
            raise ValueError(f"Checksum target does not exist: {relative_path}")
        actual = sha256(target)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {relative_path}: {actual} != {expected}")


def validate_folder(folder: Path, public: bool) -> list[Path]:
    missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Missing required files: {', '.join(missing)}")
    if not any((folder / name).is_file() for name in ARTIFACT_CONFIG_FILES):
        raise ValueError(
            "Missing artifact configuration; expected one of: "
            + ", ".join(ARTIFACT_CONFIG_FILES)
        )
    validate_checksums(folder)

    upload_files = []
    for path in sorted(item for item in folder.rglob("*") if item.is_file()):
        relative = path.relative_to(folder)
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.name.startswith(".env") or path.is_symlink():
            raise ValueError(f"Unsafe file in upload folder: {relative}")
        if path.stat().st_size <= 2 * 1024 * 1024:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = ""
            if SECRET_PATTERN.search(text):
                raise ValueError(f"Possible Hugging Face token found in {relative}")
            if "[TO CONFIRM]" in text or "ADD_VERIFIED_PRODUCTION_FILES_HERE" in text:
                raise ValueError(f"Unresolved release placeholder in {relative}")
            if public and ("/home/" in text or "/data/" in text):
                raise ValueError(f"Internal absolute path found in public file {relative}")
        upload_files.append(relative)

    if public:
        gates_path = folder / "release-gates.json"
        if not gates_path.is_file():
            raise ValueError("Public upload requires release-gates.json")
        gates = json.loads(gates_path.read_text(encoding="utf-8"))
        open_gates = [name for name, complete in gates["gates"].items() if complete is not True]
        if open_gates:
            raise ValueError("Public release gates are open: " + ", ".join(open_gates))
    return upload_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REPOS, default="metal-surface-inspection")
    parser.add_argument("--org", default="Klyff", help="Hub user or organization namespace")
    parser.add_argument("--repo-id", help="Override the default <org>/<model> repository ID")
    parser.add_argument("--public", action="store_true", help="Request a public repo; private is the default")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list files without Hub access")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folder = MODEL_ROOT / args.model
    repo_id = args.repo_id or f"{args.org}/{args.model}"
    try:
        upload_files = validate_folder(folder, public=args.public)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Release validation failed: {exc}") from exc

    visibility = "public" if args.public else "private"
    print(f"Validated {len(upload_files)} files for {repo_id} ({visibility})")
    for path in upload_files:
        print(f"  {path}")
    if args.dry_run:
        print("Dry run complete; no Hub changes were made.")
        return

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    identity = api.whoami()
    print(f"Authenticated as {identity.get('name', 'unknown')}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        visibility=visibility,
        exist_ok=True,
    )
    result = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=folder,
        ignore_patterns=IGNORED_PATTERNS,
        commit_message=f"Publish {args.model} release candidate",
    )
    print(f"Uploaded commit: {result.commit_url}")


if __name__ == "__main__":
    main()
