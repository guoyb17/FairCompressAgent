"""Read frozen Fitzpatrick manifests without importing the legacy project."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass(frozen=True)
class Sample:
    sample_id: str
    target: int
    label: str
    group: int


def _read_manifest(path: Path, num_classes: int) -> list[Sample]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"md5hash", "low", "label", "fitzpatrick"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} needs columns: {', '.join(sorted(required))}.")
        samples = []
        seen = set()
        for row_number, row in enumerate(reader, 2):
            sample_id = (row["md5hash"] or "").strip()
            try:
                target, skin_type = int(row["low"]), int(row["fitzpatrick"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{row_number}: low and fitzpatrick must be integers.") from error
            if not re.fullmatch(r"[0-9a-fA-F]{32}", sample_id) or sample_id in seen:
                raise ValueError(f"{path.name}:{row_number}: invalid or duplicate image ID.")
            if not 0 <= target < num_classes or not (row["label"] or "").strip():
                raise ValueError(f"{path.name}:{row_number}: invalid fixed class label.")
            if skin_type not in {-1, 1, 2, 3, 4, 5, 6}:
                raise ValueError(f"{path.name}:{row_number}: unsupported Fitzpatrick value {skin_type}.")
            group = -1 if skin_type == -1 else int(skin_type >= 4)
            samples.append(Sample(sample_id, target, row["label"].strip(), group))
            seen.add(sample_id)
    if not samples:
        raise ValueError(f"{path.name} is empty.")
    return samples


def read_splits(root: Path, num_classes: int = 114) -> tuple[list[Sample], list[Sample], list[str]]:
    train = _read_manifest(root / "train_score.csv", num_classes)
    validation = _read_manifest(root / "all_val.csv", num_classes)
    class_names = {}
    for sample in train:
        previous = class_names.setdefault(sample.target, sample.label)
        if previous != sample.label:
            raise ValueError("Inconsistent training class ID/name mapping.")
    if set(class_names) != set(range(num_classes)) or len(set(class_names.values())) != num_classes:
        raise ValueError(f"Training metadata must define a unique mapping for all {num_classes} classes.")
    for sample in validation:
        if class_names[sample.target] != sample.label:
            raise ValueError(f"Validation class mapping disagrees for class {sample.target}.")
    if {s.sample_id for s in train} & {s.sample_id for s in validation}:
        raise ValueError("Training and validation image IDs overlap.")
    for sample in validation:
        image_path = root / "dataset_images" / f"{sample.sample_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing validation image: {image_path}")
    return train, validation, [class_names[i] for i in range(num_classes)]


class FitzpatrickDataset(Dataset):
    def __init__(self, samples: list[Sample], image_dir: Path):
        self.samples = samples
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.Resize(128, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.CenterCrop(112),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.image_dir / f"{self.samples[index].sample_id}.jpg"
        try:
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB"))
        except OSError as error:
            raise OSError(f"Cannot decode validation image {path}: {error}") from error
        return tensor, index
