import torch
from ultralytics import YOLO
from typing import List, Dict, Tuple
import cv2
import numpy as np
from src.utils.logger import logger

class PotholeDetector:
    """YOLOv8-based pothole and road hazard detector"""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5, device: str = 'cuda'):
        """
        Initialize YOLO detector
        
        Args:
            model_path: Path to YOLOv8 model
            confidence_threshold: Detection confidence threshold
            device: 'cuda' or 'cpu'
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = device
        
        # Load model
        self.model = YOLO(model_path)
        self.model.to(device)
        logger.info(f"Loaded YOLOv8 model from {model_path}")
    
    def detect(self, image: np.ndarray, conf: float = None) -> Dict:
        """
        Detect hazards in image
        
        Args:
            image: Input image (BGR format)
            conf: Confidence threshold (overrides default)
        
        Returns:
            Dictionary with detection results
        """
        conf = conf or self.confidence_threshold
        
        # Run inference
        results = self.model(image, conf=conf, verbose=False)
        result = results[0]
        
        # Parse results
        detections = []
        for box in result.boxes:
            detection = {
                'class': result.names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].cpu().numpy().astype(int).tolist(),
                'area': self._calculate_area(box.xyxy[0].cpu().numpy())
            }
            detections.append(detection)
        
        return {
            'detections': detections,
            'image_shape': image.shape[:2],
            'num_detections': len(detections)
        }
    
    def detect_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """
        Detect hazards in batch of images
        
        Args:
            images: List of input images
        
        Returns:
            List of detection results
        """
        results = []
        for image in images:
            result = self.detect(image)
            results.append(result)
        return results
    
    @staticmethod
    def _calculate_area(bbox: np.ndarray) -> float:
        """Calculate bounding box area"""
        x1, y1, x2, y2 = bbox
        return float((x2 - x1) * (y2 - y1))
    
    def draw_detections(self, image: np.ndarray, detections: Dict) -> np.ndarray:
        """
        Draw bounding boxes on image
        
        Args:
            image: Input image
            detections: Detection results
        
        Returns:
            Image with drawn detections
        """
        output_image = image.copy()
        
        colors = {
            'pothole': (0, 0, 255),
            'crack': (255, 0, 0),
            'debris': (0, 255, 0),
            'road_marking_damage': (255, 255, 0),
            'patch': (255, 0, 255)
        }
        
        for detection in detections['detections']:
            bbox = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            color = colors.get(class_name, (255, 255, 255))
            
            # Draw bounding box
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw label
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(output_image, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return output_image
