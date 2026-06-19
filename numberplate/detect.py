"""
Detection script for Number Plate Recognition using trained YOLOv8 model

This script detects number plates in images, videos, or webcam streams,
extracts the plate text using OCR, and displays results.

Usage:
    # Detect in an image
    python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg
    
    # Detect in a video
    python detect.py --model runs/detect/plate-detector/weights/best.pt --source video.mp4
    
    # Detect from webcam (press 'q' to quit)
    python detect.py --model runs/detect/plate-detector/weights/best.pt --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ocr_reader import PlateOCRReader


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for detection configuration."""
    parser = argparse.ArgumentParser(
        description="Detect number plates and extract text from images, videos, or webcam.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detect.py --model best.pt --source image.jpg
  python detect.py --model best.pt --source video.mp4
  python detect.py --model best.pt --source 0  # Webcam
  python detect.py --model best.pt --source test_image.jpg --conf 0.5 --save
        """,
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained YOLOv8 model (.pt file)",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Source: image file, video file, or 0 for webcam",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold for detection (0.0 to 1.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Output folder for saving results",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output image/video",
    )
    parser.add_argument(
        "--ocr-method",
        choices=["rapidocr", "easyocr", "tesseract"],
        default="rapidocr",
        help="OCR engine to use for text extraction",
    )

    return parser.parse_args()


def validate_model(model_path: Path) -> bool:
    """Validate that the model file exists."""
    if not model_path.exists():
        print(f"❌ Error: Model file not found: {model_path}")
        print("   Make sure you have trained the model first using:")
        print("   python train.py --data data.yaml")
        return False

    print(f"✓ Model found: {model_path}")
    return True


def process_detections(
    frame: np.ndarray,
    results,
    ocr_reader: PlateOCRReader,
    conf_threshold: float,
) -> tuple[np.ndarray, list[str]]:
    """
    Process YOLO detections, extract plates, and recognize text.
    
    Args:
        frame: Input frame (BGR)
        results: YOLO detection results
        ocr_reader: PlateOCRReader instance for text extraction
        conf_threshold: Confidence threshold
        
    Returns:
        Annotated frame and list of detected plate texts
    """
    annotated_frame = frame.copy()
    detected_plates = []

    if len(results) == 0 or results[0].boxes is None:
        return annotated_frame, detected_plates

    boxes = results[0].boxes

    for box in boxes:
        # Get detection confidence
        confidence = float(box.conf[0])

        # Skip low confidence detections
        if confidence < conf_threshold:
            continue

        # Get bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Ensure coordinates are within frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        # Extract plate region
        plate_region = frame[y1:y2, x1:x2]

        if plate_region.size == 0:
            continue

        # Extract text using OCR
        plate_text = ocr_reader.read_plate_text(plate_region, preprocess=True)

        # Clean the text
        if plate_text:
            plate_text = ocr_reader.clean_plate_text(plate_text)
            detected_plates.append(plate_text)
            print(f"🚗 Detected plate: {plate_text} (confidence: {confidence:.2f})")

        # Draw bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Prepare label text
        label = f"{plate_text}" if plate_text else f"conf: {confidence:.2f}"

        # Put text on frame
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_bg_coords = (x1, max(20, y1 - 10))
        cv2.rectangle(
            annotated_frame,
            (text_bg_coords[0], text_bg_coords[1] - text_size[1] - 5),
            (text_bg_coords[0] + text_size[0], text_bg_coords[1] + 5),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            annotated_frame,
            label,
            text_bg_coords,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated_frame, detected_plates


def detect_in_image(
    model: YOLO,
    image_path: Path,
    ocr_reader: PlateOCRReader,
    conf_threshold: float,
    output_folder: Path,
    save_output: bool,
) -> None:
    """
    Detect number plates in a single image.
    
    Args:
        model: Trained YOLO model
        image_path: Path to input image
        ocr_reader: PlateOCRReader instance
        conf_threshold: Confidence threshold
        output_folder: Folder to save results
        save_output: Whether to save annotated image
    """
    print(f"\n📷 Processing image: {image_path}")

    # Read image
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"❌ Error: Could not read image: {image_path}")
        return

    # Run inference
    results = model.predict(source=frame, conf=conf_threshold, verbose=False)

    # Process detections
    annotated_frame, detected_plates = process_detections(
        frame, results, ocr_reader, conf_threshold
    )

    # Display result
    cv2.imshow("Number Plate Detection", annotated_frame)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save if requested
    if save_output:
        output_folder.mkdir(parents=True, exist_ok=True)
        output_path = output_folder / f"detected_{image_path.stem}.jpg"
        cv2.imwrite(str(output_path), annotated_frame)
        print(f"✓ Saved: {output_path}")

    # Print summary
    print(f"\n📊 Detection Summary:")
    print(f"   Total plates detected: {len(detected_plates)}")
    for i, plate in enumerate(detected_plates, 1):
        print(f"   {i}. {plate}")


def detect_in_video(
    model: YOLO,
    video_path: Path,
    ocr_reader: PlateOCRReader,
    conf_threshold: float,
    output_folder: Path,
    save_output: bool,
) -> None:
    """
    Detect number plates in a video or webcam stream.
    
    Args:
        model: Trained YOLO model
        video_path: Path to video file or 0 for webcam
        ocr_reader: PlateOCRReader instance
        conf_threshold: Confidence threshold
        output_folder: Folder to save results
        save_output: Whether to save annotated video
    """
    is_webcam = video_path == "0"
    source = 0 if is_webcam else str(video_path)

    if is_webcam:
        print("\n📹 Opening webcam... (press 'q' to quit)")
    else:
        print(f"\n🎬 Processing video: {video_path}")

    # Open video source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"❌ Error: Could not open video source: {video_path}")
        return

    # Get video properties
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Setup video writer if saving
    writer = None
    if save_output and not is_webcam:
        output_folder.mkdir(parents=True, exist_ok=True)
        output_path = output_folder / f"detected_{Path(video_path).stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))
        print(f"📝 Saving video to: {output_path}")

    detected_plates_all = []
    frame_count = 0

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                break

            frame_count += 1

            # Run inference every 5 frames to improve speed (can be adjusted)
            if frame_count % 5 == 0:
                results = model.predict(source=frame, conf=conf_threshold, verbose=False)
                annotated_frame, detected_plates = process_detections(
                    frame, results, ocr_reader, conf_threshold
                )

                detected_plates_all.extend(detected_plates)
            else:
                annotated_frame = frame

            # Display frame
            cv2.imshow(
                "Number Plate Detection - Press 'q' to quit", annotated_frame
            )

            # Save frame if writing video
            if writer is not None:
                writer.write(annotated_frame)

            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n⚠ Detection stopped by user")
                break

    except KeyboardInterrupt:
        print("\n⚠ Detection interrupted by user")

    finally:
        # Cleanup
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    # Print summary
    print(f"\n📊 Detection Summary:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Plates detected: {len(detected_plates_all)}")


def main() -> None:
    """Main detection function."""
    args = parse_arguments()

    # Validate model
    if not validate_model(args.model):
        return

    try:
        # Load model
        print(f"\n🔧 Loading model: {args.model}")
        model = YOLO(str(args.model))
        print("✓ Model loaded successfully")

        # Initialize OCR reader
        print(f"\n🔧 Initializing OCR reader ({args.ocr_method})...")
        ocr_reader = PlateOCRReader(method=args.ocr_method)

        # Determine source type
        is_image = (
            args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
            if not args.source == "0"
            else False
        )
        is_video = (
            args.source.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
            if not args.source == "0"
            else False
        )
        is_webcam = args.source == "0"

        print("\n" + "=" * 60)
        print("Number Plate Detection Started")
        print("=" * 60)

        # Run appropriate detection
        if is_image:
            detect_in_image(
                model,
                Path(args.source),
                ocr_reader,
                args.conf,
                args.output,
                args.save,
            )
        elif is_video or is_webcam:
            detect_in_video(
                model,
                args.source,
                ocr_reader,
                args.conf,
                args.output,
                args.save,
            )
        else:
            print(f"❌ Error: Unknown source type: {args.source}")
            print("   Supported: image files, video files, or 0 for webcam")

        print("\n" + "=" * 60)
        print("✓ Detection completed")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Detection failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
