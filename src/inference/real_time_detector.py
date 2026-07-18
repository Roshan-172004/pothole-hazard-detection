"""Real-time detection from camera feed"""
import cv2
import numpy as np
import time
from typing import Dict, Optional
from src.models.yolo_detector import PotholeDetector
from src.models.audio_classifier import AudioAnalyzer
from src.utils.logger import logger

class RealTimeDetector:
    """Real-time hazard detection from live camera feed"""
    
    def __init__(self, detector: PotholeDetector, audio_analyzer: Optional[AudioAnalyzer] = None):
        """
        Initialize real-time detector
        
        Args:
            detector: YOLOv8 detector
            audio_analyzer: Optional audio analyzer
        """
        self.detector = detector
        self.audio_analyzer = audio_analyzer
        self.hazard_history = []
        self.max_history = 30  # Keep last 30 detections
    
    def start_camera_feed(self, camera_index: int = 0, conf_threshold: float = 0.5):
        """
        Start real-time detection from camera
        
        Args:
            camera_index: Camera device index
            conf_threshold: Detection confidence threshold
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            logger.error("Cannot open camera")
            return
        
        logger.info("Starting real-time detection...")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection
                results = self.detector.detect(frame, conf=conf_threshold)
                
                # Update history
                self.hazard_history.extend(results['detections'])
                if len(self.hazard_history) > self.max_history:
                    self.hazard_history = self.hazard_history[-self.max_history:]
                
                # Draw detections
                output_frame = self.detector.draw_detections(frame, results)
                
                # Add stats overlay
                self._draw_stats_overlay(output_frame, results)
                
                # Display
                cv2.imshow('Real-time Pothole Detection', output_frame)
                
                # Exit on 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Real-time detection stopped")
    
    def _draw_stats_overlay(self, frame: np.ndarray, results: Dict):
        """
        Draw statistics overlay on frame
        
        Args:
            frame: Input frame
            results: Detection results
        """
        height = frame.shape[0]
        
        # Background
        cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, 120), (0, 255, 0), 2)
        
        # Text
        cv2.putText(frame, f"Detections: {results['num_detections']}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"History: {len(self.hazard_history)}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to exit", (20, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    def get_hazard_summary(self) -> Dict:
        """
        Get summary of detected hazards
        
        Returns:
            Dictionary with hazard statistics
        """
        if not self.hazard_history:
            return {'total_hazards': 0, 'hazard_types': {}}
        
        hazard_counts = {}
        for detection in self.hazard_history:
            hazard_type = detection['class']
            hazard_counts[hazard_type] = hazard_counts.get(hazard_type, 0) + 1
        
        return {
            'total_hazards': len(self.hazard_history),
            'hazard_types': hazard_counts,
            'unique_types': len(hazard_counts)
        }
