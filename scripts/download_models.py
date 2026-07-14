"""Script to download pre-trained models"""
import os
import sys
from pathlib import Path

def create_model_structure():
    """Create model directory structure"""
    model_dir = Path('models')
    model_dir.mkdir(exist_ok=True)
    (model_dir / 'optimized').mkdir(exist_ok=True)
    print("✓ Model directory structure created")

def download_yolo_model():
    """Download YOLOv8 nano model"""
    print("\nDownloading YOLOv8 model...")
    try:
        from ultralytics import YOLO
        
        # Load and save YOLOv8n
        model = YOLO('yolov8n.pt')
        model.save('models/yolo_pothole_detector.pt')
        print("✓ YOLOv8 model downloaded successfully")
    except Exception as e:
        print(f"✗ Error downloading YOLOv8: {e}")
        sys.exit(1)

def create_placeholder_models():
    """Create placeholder model files for setup"""
    print("\nCreating placeholder model files...")
    Path('models').mkdir(exist_ok=True)
    Path('models/optimized').mkdir(exist_ok=True)
    
    # Create empty model files as placeholders
    Path('models/audio_anomaly_classifier.pth').touch()
    Path('models/severity_estimator.pkl').touch()
    
    print("✓ Placeholder files created")
    print("Note: Download actual trained models before running inference")

if __name__ == "__main__":
    print("Setting up model directories and downloading models...\n")
    
    # Create directory structure
    create_model_structure()
    
    # Try to download YOLOv8 (requires internet)
    try:
        download_yolo_model()
    except:
        print("Could not download YOLOv8 automatically.")
        print("Create placeholder files instead? (y/n): ", end="")
        if input().lower() == 'y':
            create_placeholder_models()
    
    print("\n✓ Setup complete!")
