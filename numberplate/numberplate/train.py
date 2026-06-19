
from ultralytics import YOLO

try:
    import torch
except ImportError:
    torch = None

def main():
    
    
    
    model = YOLO("yolov8n.pt")
    device = 0 if torch is not None and torch.cuda.is_available() else "cpu"

    model.train(
        data="data_local.yaml",      
        epochs=50,            # Number of training epochs
        imgsz=640,            # Image size
        batch=8,              
        device=device,        
        workers=4,            
        project="runs/train", # Output folder
        name="number_plate_model",
        pretrained=True,
        save=True
    )

if __name__ == "__main__":
    main()