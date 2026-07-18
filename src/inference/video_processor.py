"""Real-time video processing for pothole detection"""
import cv2
import numpy as np
from typing import Dict, List, Tuple
import time
from pathlib import Path
from src.models.yolo_detector import PotholeDetector
from src.utils.logger import logger

class VideoProcessor:
    """Process video files or live camera feed for hazard detection"""
    
    def __init__(self, detector: PotholeDetector, output_path: str = None):
        """
        Initialize video processor
        
        Args:
            detector: PotholeDetector instance
            output_path: Path to save output video
        """
        self.detector = detector
        self.output_path = output_path
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    def process_video(self, video_source: str, conf_threshold: float = 0.5, 
                     frame_skip: int = 1) -> Dict:
        """
        Process video file
        
        Args:
            video_source: Path to video file or 0 for webcam
            conf_threshold: Confidence threshold
            frame_skip: Process every Nth frame
        
        Returns:
            Dictionary with detection results
        """
        cap = cv2.VideoCapture(video_source if isinstance(video_source, str) else video_source)
        
        if not cap.isOpened():
            logger.error(f"Cannot open video source: {video_source}")
            return {}
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path provided
        out = None
        if self.output_path:
            out = cv2.VideoWriter(self.output_path, self.fourcc, fps, (width, height))
        
        all_detections = []
        frame_count = 0
        processed_frames = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames
                if frame_count % frame_skip != 0:
                    if out:
                        out.write(frame)
                    continue
                
                processed_frames += 1
                
                # Detect hazards
                results = self.detector.detect(frame, conf=conf_threshold)
                all_detections.extend(results['detections'])
                
                # Draw detections
                output_frame = self.detector.draw_detections(frame, results)
                
                # Add frame info
                cv2.putText(output_frame, f"Frame: {frame_count}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(output_frame, f"Detections: {results['num_detections']}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if out:
                    out.write(output_frame)
                
                # Display
                cv2.imshow('Pothole Detection', output_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        processing_time = time.time() - start_time
        
        return {
            'total_frames': frame_count,
            'processed_frames': processed_frames,
            'total_detections': len(all_detections),
            'processing_time': processing_time,
            'fps': processed_frames / processing_time if processing_time > 0 else 0,
            'detections': all_detections
        }
    
    def process_image_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        Process batch of images
        
        Args:
            image_paths: List of image file paths
        
        Returns:
            List of detection results
        """
        results = []
        
        for image_path in image_paths:
            try:
                image = cv2.imread(image_path)
                if image is None:
                    logger.warning(f"Cannot read image: {image_path}")
                    continue
                
                detections = self.detector.detect(image)
                results.append({
                    'image_path': image_path,
                    'detections': detections['detections'],
                    'num_detections': detections['num_detections']
                })
            
            except Exception as e:
                logger.error(f"Error processing image {image_path}: {e}")
        
        return results
