from pathlib import Path
from random import Random
import shutil

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
SOURCE_DIR = DATASET_DIR / "obj_train_data"


def build_plate_label_from_char_labels(src_label_path: Path, dst_label_path: Path) -> bool:
    boxes = []

    with src_label_path.open("r", encoding="utf-8") as src_file:
        for raw_line in src_file:
            parts = raw_line.strip().split()
            if len(parts) != 5:
                continue

            try:
                _, x_center, y_center, width, height = map(float, parts)
            except ValueError:
                continue

            x1 = max(0.0, x_center - (width / 2.0))
            y1 = max(0.0, y_center - (height / 2.0))
            x2 = min(1.0, x_center + (width / 2.0))
            y2 = min(1.0, y_center + (height / 2.0))
            boxes.append((x1, y1, x2, y2))

    if not boxes:
        return False

    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)

    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    width = x2 - x1
    height = y2 - y1

    with dst_label_path.open("w", encoding="utf-8") as dst_file:
        dst_file.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    return True


def prepare_dataset_split(train_ratio: float = 0.8, seed: int = 42) -> None:
    image_paths = sorted(SOURCE_DIR.glob("*.jpg"))
    pairs = []

    for image_path in image_paths:
        label_path = image_path.with_suffix(".txt")
        if label_path.exists():
            pairs.append((image_path, label_path))

    if not pairs:
        raise FileNotFoundError(f"No image-label pairs found in: {SOURCE_DIR}")

    rng = Random(seed)
    rng.shuffle(pairs)

    split_index = max(1, int(len(pairs) * train_ratio))
    train_pairs = pairs[:split_index]
    val_pairs = pairs[split_index:] or pairs[-1:]

    train_images = DATASET_DIR / "train" / "images"
    train_labels = DATASET_DIR / "train" / "labels"
    val_images = DATASET_DIR / "valid" / "images"
    val_labels = DATASET_DIR / "valid" / "labels"

    for folder in [train_images, train_labels, val_images, val_labels]:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    train_kept = 0
    for image_path, label_path in train_pairs:
        shutil.copy2(image_path, train_images / image_path.name)
        if build_plate_label_from_char_labels(label_path, train_labels / label_path.name):
            train_kept += 1

    val_kept = 0
    for image_path, label_path in val_pairs:
        shutil.copy2(image_path, val_images / image_path.name)
        if build_plate_label_from_char_labels(label_path, val_labels / label_path.name):
            val_kept += 1

    print(
        f"Prepared dataset split: train={len(train_pairs)} ({train_kept} labeled), "
        f"val={len(val_pairs)} ({val_kept} labeled)"
    )


def train_model() -> None:
    prepare_dataset_split(train_ratio=0.8, seed=42)

    model = YOLO(str(ROOT / "yolov8n.pt"))
    model.train(
        data=str(ROOT / "data.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        project=str(ROOT / "runs"),
        name="number_plate_detector",
    )


if __name__ == "__main__":
    train_model()