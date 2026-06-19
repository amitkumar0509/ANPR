# Automatic Number Plate Recognition (ANPR) System

A complete Python-based system for training YOLOv8 models to detect vehicle number plates and extract plate text using OCR.

## 🚀 Quick Start

**First time?** Start here: [SETUP_GUIDE.md](SETUP_GUIDE.md)

**Full documentation**: [README_COMPREHENSIVE.md](README_COMPREHENSIVE.md)

## 📦 What's Included

- ✅ **train.py** - Train custom YOLOv8 model on your dataset
- ✅ **detect.py** - Detect plates in images, videos, or webcam
- ✅ **ocr_reader.py** - OCR module with preprocessing
- ✅ **ocr_folder.py** - Batch process folders of plate images
- ✅ Complete documentation and setup guide

## ⚡ Basic Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Model
```bash
python train.py --data dataset/data.yaml --epochs 50
```

### 3. Run Detection
```bash
# Image
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg

# Video
python detect.py --model runs/detect/plate-detector/weights/best.pt --source video.mp4

# Webcam
python detect.py --model runs/detect/plate-detector/weights/best.pt --source 0
```

### 4. Batch OCR (Cropped Plates)
```bash
python ocr_folder.py --input plates_folder --output results.xlsx
```

## 📚 Documentation

| File | Purpose |
|------|---------|
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Step-by-step setup for beginners |
| [README_COMPREHENSIVE.md](README_COMPREHENSIVE.md) | Complete feature documentation |
| [train.py](train.py) | Training script (see comments) |
| [detect.py](detect.py) | Detection script (see comments) |
| [ocr_reader.py](ocr_reader.py) | OCR module (see docstrings) |

## 📋 Project Structure

```
numberplate/
├── train.py                 # Training script
├── detect.py                # Detection script  
├── ocr_reader.py            # OCR module
├── ocr_folder.py            # Batch OCR
├── data.yaml                # Dataset config template
├── requirements.txt         # Dependencies
├── README.md                # This file (quick reference)
├── README_COMPREHENSIVE.md  # Full documentation
├── SETUP_GUIDE.md           # Setup instructions
└── runs/detect/plate-detector/weights/best.pt  # Trained model (after training)
```

## 🎯 Key Features

1. **Custom Model Training**: Train on your own dataset
2. **Multiple Input Formats**: Images, videos, webcam
3. **Accurate OCR**: With preprocessing and multiple engines
4. **Production Ready**: Error handling and validation
5. **Beginner Friendly**: Well-documented code
6. **Batch Processing**: Process multiple images at once

## 🛠️ System Requirements

- Python 3.8+
- GPU recommended (CPU works but slower)
- 8GB+ RAM for training
- ~2GB disk space for model and dependencies

## 📖 Common Commands

```bash
# Training
python train.py --data data.yaml
python train.py --data data.yaml --epochs 100 --batch 32
python train.py --data data.yaml --resume

# Detection
python detect.py --model best.pt --source image.jpg
python detect.py --model best.pt --source video.mp4 --save
python detect.py --model best.pt --source 0 --conf 0.5

# Batch OCR
python ocr_folder.py --input folder --output results.xlsx
```

## 🆘 Troubleshooting

- **Model not found**: Train first with `python train.py --data data.yaml`
- **Out of memory**: Reduce batch size `--batch 8`
- **Low accuracy**: Add more training images
- **Python not found**: Install Python and add to PATH

See [SETUP_GUIDE.md](SETUP_GUIDE.md#step-6-troubleshooting) for detailed solutions.

## 📝 Dataset Format

YOLO format with normalized coordinates:

```
dataset/
├── images/train/   (70-80% of images)
├── images/val/     (20-30% of images)
├── labels/train/   (corresponding .txt files)
├── labels/val/     (corresponding .txt files)
└── data.yaml       (configuration)
```

Each `.txt` file: `0 x_center y_center width height`

## 🎓 Learn More

See [README_COMPREHENSIVE.md](README_COMPREHENSIVE.md) for:
- Detailed setup instructions
- Training tips and best practices
- Detection optimization
- Troubleshooting guide
- Performance metrics
- Advanced usage

## 📄 License

Provided as-is for educational and research purposes.

---

**Status**: Production Ready | **Last Updated**: 2026-05-11 | **Python**: 3.8+