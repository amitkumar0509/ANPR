from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect number plates and read text from them.")
    parser.add_argument("--model", type=Path, required=True, help="Path to trained YOLO weights.")
    parser.add_argument("--source", type=Path, required=True, help="Image or video path.")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Folder for annotated outputs.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    return parser.parse_args()


def read_text_from_plate(plate_bgr):
    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False)
        result = reader.readtext(plate_bgr)
        text = " ".join(item[1] for item in result).strip()
        return text
    except Exception:
        try:
            import pytesseract

            gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray, config="--psm 7")
            return text.strip()
        except Exception:
            return ""


def annotate_frame(frame, model, conf: float):
    results = model.predict(source=frame, conf=conf, save=False, verbose=False)
    annotated = frame.copy()

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        crop = frame[y1:y2, x1:x2]
        text = read_text_from_plate(crop) if crop.size else ""

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = text if text else f"plate {float(box.conf[0]):.2f}"
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")
    if not args.source.exists():
        raise FileNotFoundError(f"Source file not found: {args.source}")

    args.output.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))
    suffix = args.source.suffix.lower()

    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        image = cv2.imread(str(args.source))
        if image is None:
            raise ValueError(f"Could not read image: {args.source}")

        annotated = annotate_frame(image, model, args.conf)
        output_path = args.output / f"annotated_{args.source.stem}.jpg"
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved: {output_path}")
        return

    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.source}")

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    output_path = args.output / f"annotated_{args.source.stem}.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )

    while True:
        success, frame = capture.read()
        if not success:
            break
        annotated = annotate_frame(frame, model, args.conf)
        writer.write(annotated)

    capture.release()
    writer.release()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()