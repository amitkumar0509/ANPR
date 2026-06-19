from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OCR on every image in a folder.")
    parser.add_argument("--input", type=Path, required=True, help="Folder containing plate images.")
    parser.add_argument("--output", type=Path, default=Path("ocr_results.xlsx"), help="CSV or Excel output file.")
    return parser.parse_args()


def collect_images(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_text(image, reader: RapidOCR) -> str:
    result, _ = reader(image)
    if not result:
        return ""

    parts = []
    for item in result:
        if len(item) >= 2:
            parts.append(str(item[1]).strip())
    return " ".join(part for part in parts if part)


def main() -> None:
    args = parse_args()

    if not args.input.exists() or not args.input.is_dir():
        raise NotADirectoryError(f"Input folder not found: {args.input}")

    images = collect_images(args.input)
    if not images:
        raise ValueError(f"No image files found in: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    reader = RapidOCR()

    rows = []
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            rows.append({"file": str(image_path), "text": "", "status": "unreadable"})
            continue

        text = read_text(image, reader)
        rows.append({"file": str(image_path), "text": text, "status": "ok" if text else "empty"})

    suffix = args.output.suffix.lower()
    if suffix == ".csv":
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["file", "text", "status"])
            writer.writeheader()
            writer.writerows(rows)
    elif suffix in {".xlsx", ".xlsm"}:
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "OCR Results"
        sheet.append(["file", "text", "status"])
        for row in rows:
            sheet.append([row["file"], row["text"], row["status"]])
        workbook.save(args.output)
    else:
        raise ValueError("Output file must end with .csv, .xlsx, or .xlsm")

    print(f"Saved OCR results to {args.output}")


if __name__ == "__main__":
    main()