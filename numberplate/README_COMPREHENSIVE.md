# Automatic Number Plate Recognition (ANPR) System

A complete Python-based ANPR system that trains a custom YOLOv8 model to detect vehicle number plates and extract the plate text using OCR.

## 📋 Features

- ✅ **Custom YOLOv8 Training**: Train on your own dataset
- ✅ **Plate Detection**: Detect number plates in images, videos, or webcam streams
- ✅ **OCR Text Extraction**: Extract plate text with preprocessing and multiple OCR engines
- ✅ **Batch Processing**: Process entire folders of plate images
- ✅ **Easy to Use**: Simple command-line interface
- ✅ **Production Ready**: Error handling and validation included
- ✅ **Beginner Friendly**: Well-commented code and comprehensive documentation

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd numberplate

# Create and activate virtual environment (Optional but recommended)
python -m venv venv
venv\Scripts\activate  # On Windows
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Organize your dataset in YOLO format:

```
dataset/
├── images/
│   ├── train/        (training images)
│   └── val/          (validation images)
└── labels/
    ├── train/        (YOLO format .txt files)
    └── val/          (YOLO format .txt files)
```

Each image should have a corresponding `.txt` label file with the same name.

**YOLO Label Format** (for each detection in an image):
```
<class_id> <x_center> <y_center> <width> <height>
```

Where:
- `class_id`: 0 (for number plate)
- Coordinates are normalized (0.0 to 1.0) relative to image size

**Example label file** (image_001.txt):
```
0 0.5 0.4 0.3 0.15
```

### 3. Create Dataset Configuration

Create `data.yaml` in your dataset folder:

```yaml
path: /absolute/path/to/dataset
nc: 1
names:
  0: plate
```

### 4. Train the Model

```bash
# Basic training
python train.py --data data.yaml

# Advanced training
python train.py --data data.yaml --epochs 100 --batch 32 --imgsz 640 --model yolov8m.pt

# Resume interrupted training
python train.py --data data.yaml --resume
```

**Training Options**:
- `--data`: Path to data.yaml
- `--model`: Model size (yolov8n/s/m/l/x, default: yolov8n)
- `--epochs`: Number of training epochs (default: 50)
- `--imgsz`: Training image size (default: 640)
- `--batch`: Batch size (default: 16)
- `--patience`: Early stopping patience (default: 20)
- `--device`: GPU device or 'cpu' (default: 0)
- `--resume`: Resume from last checkpoint

**Output**: Trained model saved as `runs/detect/plate-detector/weights/best.pt`

### 5. Run Detection

```bash
# Detect in image
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg

# Detect in video
python detect.py --model runs/detect/plate-detector/weights/best.pt --source video.mp4

# Detect from webcam (press 'q' to quit)
python detect.py --model runs/detect/plate-detector/weights/best.pt --source 0

# Save results
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg --save
```

**Detection Options**:
- `--model`: Path to trained .pt model (required)
- `--source`: Image file, video file, or 0 for webcam (required)
- `--conf`: Confidence threshold (default: 0.5)
- `--output`: Output folder (default: outputs/)
- `--save`: Save annotated image/video
- `--ocr-method`: OCR engine (rapidocr/easyocr/tesseract, default: rapidocr)

### 6. Batch OCR Processing

Extract text from a folder of plate images:

```bash
# Process all images in a folder
python ocr_folder.py --input path/to/plates --output results.xlsx

# Or use CSV output
python ocr_folder.py --input path/to/plates --output results.csv
```

## 📁 Project Structure

```
numberplate/
├── train.py                 # Training script
├── detect.py                # Detection/inference script
├── ocr_reader.py            # OCR module with preprocessing
├── ocr_folder.py            # Batch OCR processing
├── data.yaml                # Dataset configuration template
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── runs/
│   └── detect/
│       └── plate-detector/
│           └── weights/
│               └── best.pt  # Trained model
└── outputs/                 # Detection results (created after first run)
```

## 📊 Training Details

### Model Selection

The script supports YOLOv8 in different sizes:

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| YOLOv8n | Nano | ⚡ Fastest | Lower | Real-time on CPU |
| YOLOv8s | Small | ⚡⚡ | Medium | Balanced |
| YOLOv8m | Medium | ⚡⚡⚡ | Good | Recommended |
| YOLOv8l | Large | 🐢 | High | Maximum accuracy |
| YOLOv8x | XLarge | 🐢🐢 | Highest | GPU required |

### Recommended Settings

```bash
# For 2-3 hours training (good results)
python train.py --data data.yaml --epochs 50 --batch 16 --imgsz 640

# For better accuracy (longer training)
python train.py --data data.yaml --epochs 100 --batch 32 --imgsz 640 --model yolov8m.pt

# For fastest training (quick testing)
python train.py --data data.yaml --epochs 20 --batch 8 --imgsz 416
```

## 🔍 Detection Details

### OCR Preprocessing

The system applies these preprocessing steps for better OCR accuracy:

1. **Grayscale Conversion**: Reduces noise and color variations
2. **Bilateral Filtering**: Smooths while preserving edges
3. **Adaptive Thresholding**: Handles varying lighting conditions
4. **Text Extraction**: Removes low-confidence detections

### OCR Engines

**RapidOCR (Default - Recommended)**:
- ✅ Fast and accurate
- ✅ No system dependencies
- ✅ Works well on Windows
- ✅ Already installed

**EasyOCR**:
- More accurate but slower
- Requires build tools on Windows
- Better for complex plates

**Tesseract**:
- Requires separate system installation
- Lightweight but less accurate
- Good for simple plates

## 🎯 Best Practices

### Dataset Preparation

1. **Image Quality**: Use high-quality, clear images
2. **Variety**: Include different angles, lighting, weather conditions
3. **Annotations**: Ensure accurate bounding boxes around plates
4. **Data Split**: 70-80% training, 20-30% validation
5. **Minimum Size**: At least 100-200 images for training

### Training Tips

1. Start with `yolov8n` for quick testing
2. Use `--patience` to avoid overfitting
3. Monitor GPU memory usage
4. Save checkpoints regularly
5. Use smaller `--imgsz` (416) if GPU memory is limited

### Detection Tips

1. Adjust `--conf` threshold based on your needs
   - Lower (0.3-0.4): More detections, more false positives
   - Higher (0.7-0.9): Fewer detections, higher precision
2. Process videos in batches if memory is limited
3. Use webcam with `--source 0` for real-time detection

## 🐛 Troubleshooting

### "Model file not found"
```bash
# Train the model first
python train.py --data data.yaml
```

### "Dataset configuration not found"
```bash
# Create data.yaml in your dataset directory with correct path
```

### "Out of memory" during training
```bash
# Reduce batch size or image size
python train.py --data data.yaml --batch 8 --imgsz 416
```

### Low OCR accuracy
```bash
# Try different OCR engine
python detect.py --model best.pt --source image.jpg --ocr-method easyocr

# Improve dataset lighting consistency
# Use better quality images
```

### Detection not finding plates
```bash
# Lower confidence threshold
python detect.py --model best.pt --source image.jpg --conf 0.3

# Retrain with more diverse data
```

## 📈 Performance Metrics

After training, check the results:

```
runs/detect/plate-detector/results.csv
```

Key metrics:
- **mAP@50**: Mean Average Precision at 0.50 IoU
- **mAP@50-95**: Mean Average Precision at 0.50-0.95 IoU
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

## 🔧 Advanced Usage

### Resuming Training

```bash
# Continue from last checkpoint
python train.py --data data.yaml --resume
```

### Custom Training Configuration

Edit `train.py` to modify default parameters:

```python
# Inside train.py, in the train_model() function
model.train(
    data=str(data_path),
    epochs=epochs,
    imgsz=imgsz,
    batch=batch_size,
    augment=True,          # Data augmentation
    patience=patience,     # Early stopping
    # Add more parameters as needed
)
```

### Batch Processing with Results Export

```bash
# Process folder and export to Excel
python ocr_folder.py --input C:\path\to\plates --output results.xlsx --method rapidocr
```

## 📚 References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [RapidOCR GitHub](https://github.com/RapidAI/RapidOCR)
- [OpenCV Documentation](https://docs.opencv.org/)

## 📝 License

This project is provided as-is for educational and research purposes.

## 💬 Support

For issues and questions:

1. Check the troubleshooting section
2. Verify dataset format is correct
3. Ensure all dependencies are installed
4. Check GPU/CPU availability

## 🎓 Learning Resources

### YOLO Annotation Format

Each `.txt` label file contains one line per detection:

```
<class_id> <x_center> <y_center> <width> <height>
```

Example for an image with one plate:
```
0 0.45 0.35 0.25 0.12
```

Means: plate class, centered at 45% from left, 35% from top, 25% width, 12% height

### Tips for Better Results

1. **Data Quality**: Clean, well-annotated data is crucial
2. **Augmentation**: YOLOv8 applies random augmentation during training
3. **Patience**: Training with high patience (20-30) prevents overfitting
4. **Validation**: Always use separate validation set

---

**Created**: ANPR System with YOLOv8 and OCR  
**Last Updated**: 2026-05-11  
**Python Version**: 3.8+  
**Status**: Production Ready
