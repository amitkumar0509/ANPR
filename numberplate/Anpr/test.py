import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run number plate detection")
	parser.add_argument(
		"--weights",
		type=str,
		default=str(ROOT / "runs" / "number_plate_detector" / "weights" / "best.pt"),
		help="Path to trained YOLO weights",
	)
	parser.add_argument(
		"--source",
		type=str,
		default=str(ROOT / "dataset" / "valid" / "images"),
		help="Image, directory, video path, URL, or webcam index (0)",
	)
	parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
	parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
	parser.add_argument("--save-txt", action="store_true", help="Save label predictions")
	return parser.parse_args()


def run_inference() -> None:
	args = parse_args()

	model = YOLO(args.weights)
	model.predict(
		source=args.source,
		conf=args.conf,
		imgsz=args.imgsz,
		save=True,
		save_txt=args.save_txt,
		project=str(ROOT / "runs"),
		name="number_plate_predict",
	)


if __name__ == "__main__":
	run_inference()
