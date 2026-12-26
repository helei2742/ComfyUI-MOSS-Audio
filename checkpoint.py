"""Resolve local MOSS checkpoints. Only JSON and safetensors are read."""

import json
import logging
from pathlib import Path

FOLDER = "moss-audio"
INDEX = "model.safetensors.index.json"


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def weight_files(directory: Path) -> list[Path]:
    index = directory / INDEX
    if index.is_file():
        names = sorted(set(read_json(index)["weight_map"].values()))
        if not names or any(
            not name.endswith(".safetensors") or Path(name).name != name
            or "/" in name or "\\" in name or ":" in name for name in names
        ):
            raise ValueError(f"Invalid shard list in {index}")
    else:
        names = ["model.safetensors"]
    paths = [directory / name for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing MOSS-Audio weights: {path}")
    return paths


def discover(roots) -> dict[str, Path]:
    models = {}
    for root in map(Path, roots):
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if not (folder / "config.json").is_file():
                continue
            try:
                config = read_json(folder / "config.json")
                if not isinstance(config, dict) or config.get("model_type") != "moss_audio":
                    continue
                weight_files(folder)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                logging.debug("Skipping incomplete checkpoint %s: %s", folder, error)
                continue
            models.setdefault(folder.name, folder)
    return models
