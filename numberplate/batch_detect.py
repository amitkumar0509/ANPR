"""
Batch Detection Script for Number Plate Recognition

This script processes ALL images in a folder, detects number plates,
extracts plate text, and saves results to CSV/Excel.

Usage:
    python batch_detect.py --model runs/detect/plate-detector/weights/best.pt --input C:\path\to\images --output results.xlsx
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ocr_reader import PlateOCRReader


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Batch detect number plates in a folder of images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_detect.py --model best.pt --input C:\\path\\to\\images --output results.xlsx
  python batch_detect.py --model best.pt --input C:\\path\\to\\images --output results.csv --conf 0.4
        """,
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained YOLOv8 model (.pt file)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Folder containing images to process",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("batch_results.xlsx"),
        help="Output file for results (CSV or Excel)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold for detection (0.0 to 1.0)",
    )
    parser.add_argument(
        "--ocr-method",
        choices=["rapidocr", "easyocr", "tesseract"],
        default="rapidocr",
        help="OCR engine to use",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save annotated images to output folder",
    )

    return parser.parse_args()


def collect_images(folder: Path) -> list[Path]:
    """Collect all image files from folder."""
    images = [
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images)


def process_image(
    image_path: Path,
    model: YOLO,
    ocr_reader: PlateOCRReader,
    conf_threshold: float,
) -> dict:
    """
    Process a single image and detect plates.
    
    Returns:
        Dictionary with image info and detected plates
    """
    result = {
        "file": str(image_path),
        "filename": image_path.name,
        "plates_detected": 0,
        "plate_texts": [],
        "status": "ok",
        "error": "",
    }

    try:
        # Read image
        frame = cv2.imread(str(image_path))
        if frame is None:
            result["status"] = "error"
            result["error"] = "Could not read image"
            return result

        # Run detection
        predictions = model.predict(source=frame, conf=conf_threshold, verbose=False)

        if len(predictions) == 0 or predictions[0].boxes is None:
            result["status"] = "no_plates"
            return result

        boxes = predictions[0].boxes
        annotated_frame = frame.copy()

        # Process each detection
        for box in boxes:
            confidence = float(box.conf[0])

            if confidence < conf_threshold:
                continue

            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            # Extract plate
            plate_region = frame[y1:y2, x1:x2]

            if plate_region.size == 0:
                continue

            # Extract text
            plate_text = ocr_reader.read_plate_text(plate_region, preprocess=True)

            if plate_text:
                plate_text = ocr_reader.clean_plate_text(plate_text)
                result["plate_texts"].append(plate_text)
                result["plates_detected"] += 1

            # Draw on frame
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = plate_text if plate_text else f"{confidence:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        # Store annotated frame
        result["annotated_frame"] = annotated_frame if result["plates_detected"] > 0 else None

        if result["plates_detected"] == 0:
            result["status"] = "no_plates"

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def save_results_excel(results: list[dict], output_path: Path) -> None:
    """Save results to Excel file."""
    try:
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Detection Results"

        # Header
        sheet.append(["File", "Filename", "Plates Found", "Plate Text", "Status"])

        # Data
        for result in results:
            plates_text = " | ".join(result["plate_texts"]) if result["plate_texts"] else ""
            sheet.append(
                [
                    result["file"],
                    result["filename"],
                    result["plates_detected"],
                    plates_text,
                    result["status"],
                ]
            )

        workbook.save(output_path)
        print(f"✓ Results saved to Excel: {output_path}")

    except Exception as e:
        print(f"⚠ Error saving Excel: {e}")


def save_results_csv(results: list[dict], output_path: Path) -> None:
    """Save results to CSV file."""
    try:
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["file", "filename", "plates_detected", "plate_texts", "status"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()

            for result in results:
                plates_text = " | ".join(result["plate_texts"]) if result["plate_texts"] else ""
                writer.writerow(
                    {
                        "file": result["file"],
                        "filename": result["filename"],
                        "plates_detected": result["plates_detected"],
                        "plate_texts": plates_text,
                        "status": result["status"],
                    }
                )

        print(f"✓ Results saved to CSV: {output_path}")

    except Exception as e:
        print(f"⚠ Error saving CSV: {e}")


def main() -> None:
    """Main batch detection function."""
    args = parse_arguments()

    # Validate inputs
    if not args.model.exists():
        print(f"❌ Error: Model not found: {args.model}")
        print("   Train the model first: python train.py --data data.yaml")
        return

    if not args.input.exists() or not args.input.is_dir():
        print(f"❌ Error: Input folder not found: {args.input}")
        return

    # Collect images
    images = collect_images(args.input)
    if not images:
        print(f"❌ Error: No images found in: {args.input}")
        print(f"   Supported formats: {', '.join(IMAGE_EXTENSIONS)}")
        return

    print("\n" + "=" * 70)
    print("BATCH NUMBER PLATE DETECTION")
    print("=" * 70)
    print(f"📂 Input folder: {args.input}")
    print(f"📊 Images found: {len(images)}")
    print(f"🎯 Confidence threshold: {args.conf}")
    print(f"💾 Output file: {args.output}")

    # Load model
    print(f"\n🔧 Loading model: {args.model}")
    try:
        model = YOLO(str(args.model))
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # Initialize OCR
    print(f"🔧 Initializing OCR ({args.ocr_method})...")
    try:
        ocr_reader = PlateOCRReader(method=args.ocr_method)
    except Exception as e:
        print(f"❌ Error initializing OCR: {e}")
        return

    # Process images
    print(f"\n🚀 Processing {len(images)} images...\n")

    results = []
    plates_found_total = 0
    images_with_plates = 0

    for i, image_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] Processing: {image_path.name}...", end=" ", flush=True)

        result = process_image(image_path, model, ocr_reader, args.conf)
        results.append(result)

        if result["status"] == "ok":
            if result["plates_detected"] > 0:
                plates_found_total += result["plates_detected"]
                images_with_plates += 1
                print(f"✓ Found {result['plates_detected']} plate(s): {', '.join(result['plate_texts'])}")
            else:
                print("⊘ No plates found")
        elif result["status"] == "error":
            print(f"❌ Error: {result['error']}")
        else:
            print("⊘ No plates detected")

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.suffix.lower() == ".csv":
        save_results_csv(results, args.output)
    else:
        save_results_excel(results, args.output)

    # Print summary
    print("\n" + "=" * 70)
    print("DETECTION SUMMARY")
    print("=" * 70)
    print(f"✓ Total images processed: {len(images)}")
    print(f"✓ Images with plates: {images_with_plates}")
    print(f"✓ Total plates detected: {plates_found_total}")
    print(f"📊 Success rate: {(images_with_plates/len(images)*100):.1f}%")
    print(f"💾 Results saved to: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
