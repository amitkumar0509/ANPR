"""
Training script for custom YOLOv8 Number Plate Detection Model

This script trains a YOLOv8 model to detect number plates in vehicle images.
The trained model is saved as best.pt which can be used for inference.

Usage:
    python train.py --data data.yaml --epochs 50 --imgsz 640 --batch 16
    python train.py --data data.yaml --epochs 100 --resume  # Resume from last checkpoint
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model for number plate detection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --data data.yaml
  python train.py --data data.yaml --epochs 100 --batch 32
  python train.py --data data.yaml --resume  # Resume from last checkpoint
        """,
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to dataset configuration file (data.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        help="YOLOv8 model size (n=nano, s=small, m=medium, l=large, x=xlarge)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (iterations through dataset)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size (square)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for training",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience (epochs without improvement)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="GPU device to use (0 for first GPU, 'cpu' for CPU-only)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Project folder for saving results",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="plate-detector",
        help="Name of the training run",
    )

    return parser.parse_args()


def validate_dataset(data_path: Path) -> bool:
    """
    Validate that the dataset configuration file exists and is valid.
    
    Args:
        data_path: Path to data.yaml file
        
    Returns:
        True if valid, False otherwise
    """
    if not data_path.exists():
        print(f"❌ Error: Dataset file not found: {data_path}")
        print("   Create a data.yaml file in your dataset directory.")
        return False

    print(f"✓ Dataset configuration found: {data_path}")
    return True


def train_model(
    data_path: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch_size: int,
    patience: int,
    device: str,
    resume: bool,
    project: str,
    run_name: str,
) -> bool:
    """
    Train YOLOv8 model for number plate detection.
    
    Args:
        data_path: Path to data.yaml configuration file
        model_name: YOLOv8 model size (e.g., 'yolov8n.pt')
        epochs: Number of training epochs
        imgsz: Input image size
        batch_size: Training batch size
        patience: Early stopping patience
        device: GPU/CPU device to use
        resume: Whether to resume from checkpoint
        project: Output project directory
        run_name: Name of the training run
        
    Returns:
        True if training succeeded, False otherwise
    """
    try:
        print("\n" + "=" * 60)
        print("YOLOv8 Number Plate Detector - Training")
        print("=" * 60)

        # Load the model (downloads if not exists)
        print(f"\n📦 Loading model: {model_name}")
        model = YOLO(model_name)

        # Display model info
        print(f"✓ Model loaded successfully")

        # Start training
        print("\n🚀 Starting training...")
        print(f"   Epochs: {epochs}")
        print(f"   Image size: {imgsz}x{imgsz}")
        print(f"   Batch size: {batch_size}")
        print(f"   Patience: {patience}")
        print(f"   Device: {device}")

        results = model.train(
            data=str(data_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            patience=patience,
            device=device,
            resume=resume,
            project=project,
            name=run_name,
            save=True,
            verbose=True,
        )

        print("\n" + "=" * 60)
        print("✓ Training completed successfully!")
        print("=" * 60)

        # Show results location
        model_path = Path(project) / run_name / "weights" / "best.pt"
        if model_path.exists():
            print(f"\n📂 Results saved to: {Path(project) / run_name}")
            print(f"🎯 Best model: {model_path}")
            print(f"\nYou can now use this model for detection:")
            print(f"   python detect.py --model {model_path} --source image.jpg")
        else:
            print(f"⚠ Warning: Best model not found at expected location")

        return True

    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main() -> None:
    """Main training function."""
    args = parse_arguments()

    # Validate dataset exists
    if not validate_dataset(args.data):
        return

    # Train the model
    success = train_model(
        data_path=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        patience=args.patience,
        device=args.device,
        resume=args.resume,
        project=args.project,
        run_name=args.name,
    )

    exit(0 if success else 1)


if __name__ == "__main__":
    main()
