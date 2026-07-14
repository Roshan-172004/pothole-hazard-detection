from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import cv2
from io import BytesIO
from PIL import Image

from src.models.yolo_detector import PotholeDetector
from src.utils.logger import logger
from src.utils.config import Config

# Load configuration
config = Config()

# Initialize models
try:
    detector = PotholeDetector(
        model_path=config.model_config['models']['yolo_detector'],
        confidence_threshold=config.model_config['yolo']['confidence_threshold'],
        device=config.device
    )
    logger.info("Models loaded successfully")
except Exception as e:
    logger.error(f"Error loading models: {e}")
    raise

# Create FastAPI app
app = FastAPI(
    title="Pothole & Road Hazard Detection API",
    description="Real-time detection of road hazards using YOLOv8 and audio analysis",
    version="1.0.0"
)

# Pydantic models
class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    bbox: List[int]
    area: float

class FrameDetectionResponse(BaseModel):
    status: str
    num_detections: int
    detections: List[DetectionResult]
    processing_time: float

# Routes
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Pothole & Road Hazard Detection API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "API is running"}

@app.post("/api/detect/frame")
async def detect_frame(file: UploadFile = File(...)):
    """
    Detect hazards in a single image
    
    Args:
        file: Image file (jpg, png, etc.)
    
    Returns:
        Detection results
    """
    try:
        # Read image
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Run detection
        import time
        start_time = time.time()
        results = detector.detect(image_np)
        processing_time = time.time() - start_time
        
        # Format response
        detections = []
        for det in results['detections']:
            detections.append({
                'class_name': det['class'],
                'confidence': det['confidence'],
                'bbox': det['bbox'],
                'area': det['area']
            })
        
        return {
            'status': 'success',
            'num_detections': results['num_detections'],
            'detections': detections,
            'processing_time': processing_time
        }
    
    except Exception as e:
        logger.error(f"Error in frame detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/models/info")
async def get_models_info():
    """Get information about loaded models"""
    return {
        'yolo_model': config.model_config['models']['yolo_detector'],
        'yolo_classes': config.yolo_classes,
        'confidence_threshold': config.model_config['yolo']['confidence_threshold'],
        'device': config.device
    }

@app.get("/api/config")
async def get_config():
    """Get current configuration"""
    return {
        'model_config': config.model_config,
        'training_config': config.training_config
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
