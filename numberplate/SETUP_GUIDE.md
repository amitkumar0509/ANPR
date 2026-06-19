# ANPR System - Setup Guide for Beginners

This guide walks you through setting up the ANPR system step-by-step from scratch.

## Step 1: Prepare Your Environment

### 1a. Install Python (if not already installed)

- Download Python 3.9 or later from https://www.python.org/downloads/
- During installation, **CHECK** "Add Python to PATH"
- Verify installation:
  ```bash
  python --version
  ```

### 1b. Choose Your Working Directory

```bash
# Navigate to your desired location
cd C:\Users\YourName\Documents
# or wherever you prefer
```

## Step 2: Set Up the Project

### 2a. Get the ANPR Code

You can either:
- Clone the repository, or
- Download as ZIP and extract

```bash
# After extracting/cloning, navigate to the folder
cd numberplate
```

### 2b. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux
```

You should see `(venv)` at the start of your terminal line.

### 2c. Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt
```

This will install:
- PyTorch (deep learning framework)
- YOLOv8 (object detection)
- OpenCV (computer vision)
- RapidOCR (text recognition)
- And other utilities

⚠️ **This may take 5-10 minutes** depending on your internet speed.

## Step 3: Prepare Your Dataset

### 3a. Organize Your Images

Create this folder structure:

```
dataset/
├── images/
│   ├── train/          (70-80% of your images here)
│   └── val/            (20-30% of your images here)
└── labels/
    ├── train/          (corresponding .txt files)
    └── val/            (corresponding .txt files)
```

### 3b. Create Annotation Labels

For each image, create a `.txt` file with the same name.

**Example**: If you have `car001.jpg`, create `car001.txt`

Inside each `.txt` file, write:
```
0 x_center y_center width height
```

Where:
- `0` = class ID (0 for number plate)
- `x_center`, `y_center` = coordinates of plate center (as 0.0-1.0)
- `width`, `height` = plate dimensions (as 0.0-1.0)

**How to calculate** for an image 640x480:
- If plate is at position (100, 80) with size (120, 60):
  - x_center = 100 / 640 = 0.156 (center x: 100 + 60 = 160 / 640 = 0.25)
  - y_center = 80 / 480 = 0.167 (center y: 80 + 30 = 110 / 480 = 0.229)
  - width = 120 / 640 = 0.1875
  - height = 60 / 480 = 0.125
  
Result in `car001.txt`:
```
0 0.25 0.229 0.1875 0.125
```

**Tools for annotation** (easier way):
- **LabelImg**: https://github.com/heartexlabs/labelImg
- **Roboflow**: https://roboflow.com/ (free version available)

### 3c. Create data.yaml

In your `dataset/` folder, create a file named `data.yaml`:

```yaml
path: C:\Users\YourName\Documents\numberplate\dataset
nc: 1
names:
  0: plate
```

Replace the path with your actual dataset path.

### 3d. Verify Structure

Your final structure should look like:
```
dataset/
├── data.yaml
├── images/
│   ├── train/
│   │   ├── car001.jpg
│   │   ├── car002.jpg
│   │   └── ... (more images)
│   └── val/
│       ├── car050.jpg
│       └── ... (more images)
└── labels/
    ├── train/
    │   ├── car001.txt
    │   ├── car002.txt
    │   └── ...
    └── val/
        ├── car050.txt
        └── ...
```

## Step 4: Train Your Model

### 4a. Start Training

Open terminal in the `numberplate` folder and run:

```bash
python train.py --data C:\path\to\dataset\data.yaml
```

### 4b. Monitor Training

You'll see output like:
```
======================================================
YOLOv8 Number Plate Detector - Training
======================================================

📦 Loading model: yolov8n.pt
✓ Model loaded successfully

🚀 Starting training...
   Epochs: 50
   Image size: 640x640
   Batch size: 16
   Device: 0
```

Training will run and display progress. This can take:
- **30 mins - 2 hours** depending on dataset size and GPU
- **Slower on CPU** (can take 5-10+ hours)

### 4c. Wait for Completion

When done, you'll see:
```
✓ Training completed successfully!

📂 Results saved to: runs/detect/plate-detector
🎯 Best model: runs/detect/plate-detector/weights/best.pt
```

**Your trained model is now at**: `runs/detect/plate-detector/weights/best.pt`

## Step 5: Run Detection

### 5a. Detect in a Single Image

```bash
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg
```

This will:
1. Load your trained model
2. Detect all plates in the image
3. Extract text from each plate using OCR
4. Display the result on screen

### 5b. Detect in a Video

```bash
python detect.py --model runs/detect/plate-detector/weights/best.pt --source video.mp4
```

### 5c. Detect from Webcam

```bash
python detect.py --model runs/detect/plate-detector/weights/best.pt --source 0
```

Press `q` to quit.

### 5d. Save Results

```bash
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg --save
```

Results will be in the `outputs/` folder.

## Step 6: Troubleshooting

### ❌ "CUDA out of memory"
**Solution**: Reduce batch size during training
```bash
python train.py --data data.yaml --batch 8
```

### ❌ "Module not found" errors
**Solution**: Make sure virtual environment is activated
```bash
# Windows
venv\Scripts\activate
```

### ❌ "Model file not found"
**Solution**: Train the model first, or check the path

### ❌ Low accuracy / Few plates detected
**Solutions**:
- Add more training images (need at least 100-200)
- Improve image quality and annotations
- Train for more epochs:
  ```bash
  python train.py --data data.yaml --epochs 100
  ```

## Quick Commands Reference

```bash
# Activate environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train model
python train.py --data dataset/data.yaml

# Detect in image
python detect.py --model runs/detect/plate-detector/weights/best.pt --source image.jpg

# Detect in video
python detect.py --model runs/detect/plate-detector/weights/best.pt --source video.mp4

# Detect from webcam
python detect.py --model runs/detect/plate-detector/weights/best.pt --source 0

# Batch process plates folder
python ocr_folder.py --input plates_folder --output results.xlsx
```

## Tips for Success

### ✅ Good Dataset Preparation
- Use clear, high-quality images
- Include various angles and lighting
- Ensure accurate annotations
- Have at least 100-200 images
- Split 80% train, 20% validation

### ✅ Good Training
- Start with 50 epochs, increase if needed
- Use patience to prevent overfitting
- Monitor the terminal output
- Don't stop training too early

### ✅ Good Detection
- Lower confidence if missing plates
- Increase confidence if too many false positives
- Try different OCR methods if text is wrong
- Save results to check quality

## Next Steps

After setup:

1. **Read the comprehensive guide**: See `README_COMPREHENSIVE.md`
2. **Experiment**: Try different training configurations
3. **Improve**: Add more/better images to improve accuracy
4. **Deploy**: Use the model in production

## Getting Help

1. Check if Python is installed: `python --version`
2. Check if virtual environment is activated
3. Check if all files are in the right folders
4. Read error messages carefully - they often explain the problem
5. Try installing packages individually:
   ```bash
   pip install torch
   pip install ultralytics
   pip install opencv-python
   ```

---

**Congratulations!** 🎉 You now have a working ANPR system!
