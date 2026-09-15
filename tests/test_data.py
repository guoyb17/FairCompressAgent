import csv

import pytest
Image = pytest.importorskip("PIL.Image", reason="Install the evaluation extra for image/model checks.")
torch = pytest.importorskip("torch", reason="Install the evaluation extra for image/model checks.")

from faircompressagent.data import FitzpatrickDataset, read_splits
from faircompressagent.evaluation import load_model


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["md5hash", "low", "label", "fitzpatrick"])
        writer.writerows(rows)


@pytest.fixture
def data_root(tmp_path):
    (tmp_path / "dataset_images").mkdir()
    write_manifest(tmp_path / "train_score.csv", [
        [f"{0:032x}", 0, "class-a", 1], [f"{1:032x}", 1, "class-b", 6],
    ])
    write_manifest(tmp_path / "all_val.csv", [
        [f"{2:032x}", 0, "class-a", 3], [f"{3:032x}", 1, "class-b", 4],
        [f"{4:032x}", 0, "class-a", -1],
    ])
    for i in (2, 3, 4):
        Image.new("L", (160, 256), 255).save(tmp_path / "dataset_images" / f"{i:032x}.jpg")
    # An unreadable test manifest must not affect evaluation.
    (tmp_path / "all_test.csv").write_text("do not parse me", encoding="utf-8")
    return tmp_path


def test_frozen_mapping_preprocessing_and_groups(data_root):
    train, validation, labels = read_splits(data_root, 2)
    assert len(train) == 2
    assert labels == ["class-a", "class-b"]
    assert [sample.group for sample in validation] == [0, 1, -1]
    tensor, index = FitzpatrickDataset(validation, data_root / "dataset_images")[0]
    assert tensor.shape == (3, 112, 112)
    assert index == 0
    assert tensor.dtype == torch.float32
    assert torch.all(tensor == 1)  # RGB conversion, no mean/std normalization.


def test_missing_image_is_not_skipped(data_root):
    missing = data_root / "dataset_images" / f"{3:032x}.jpg"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="Missing validation image"):
        read_splits(data_root, 2)


def test_bad_validation_mapping_fails(data_root):
    write_manifest(data_root / "all_val.csv", [[f"{2:032x}", 0, "class-b", 1]])
    with pytest.raises(ValueError, match="mapping disagrees"):
        read_splits(data_root, 2)


def test_incomplete_training_mapping_fails(data_root):
    with pytest.raises(ValueError, match="unique mapping for all 114"):
        read_splits(data_root)


def test_split_overlap_fails(data_root):
    write_manifest(data_root / "all_val.csv", [[f"{0:032x}", 0, "class-a", 1]])
    with pytest.raises(ValueError, match="overlap"):
        read_splits(data_root, 2)


def test_truncated_csv_row_has_clear_error(data_root):
    write_manifest(data_root / "all_val.csv", [[f"{2:032x}", 0]])
    with pytest.raises(ValueError, match="integers"):
        read_splits(data_root, 2)


def test_corrupt_image_has_path(data_root):
    _, validation, _ = read_splits(data_root, 2)
    path = data_root / "dataset_images" / f"{2:032x}.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(OSError, match="Cannot decode validation image"):
        FitzpatrickDataset(validation, path.parent)[0]


def test_wrong_checkpoint_fails_strictly(tmp_path):
    path = tmp_path / "wrong.pth"
    torch.save({"state_dict": {"classifier.6.weight": torch.zeros(2, 2)}}, path)
    with pytest.raises(ValueError, match="does not match VGG-11/112 with 114 classes"):
        load_model(path)


def test_pickled_module_does_not_trigger_unsafe_loading(tmp_path):
    path = tmp_path / "module.pth"
    torch.save(torch.nn.Linear(1, 1), path)
    with pytest.raises(ValueError, match="Cannot load checkpoint with weights_only=True"):
        load_model(path)
