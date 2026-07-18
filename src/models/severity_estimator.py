"""Severity estimation for hazards"""
import numpy as np
from typing import Dict
from src.utils.logger import logger

class SeverityEstimator:
    """Estimate hazard severity based on multiple factors"""
    
    def __init__(self, 
                 size_weight: float = 0.4,
                 location_weight: float = 0.3,
                 confidence_weight: float = 0.3):
        """
        Initialize severity estimator
        
        Args:
            size_weight: Weight for hazard size
            location_weight: Weight for location (road position)
            confidence_weight: Weight for detection confidence
        """
        self.size_weight = size_weight
        self.location_weight = location_weight
        self.confidence_weight = confidence_weight
    
    def estimate_severity(self, detection: Dict, image_shape: tuple) -> float:
        """
        Estimate severity of detected hazard
        
        Args:
            detection: Detection result dictionary
            image_shape: Image shape (height, width)
        
        Returns:
            Severity score (0-1)
        """
        # Get bbox dimensions
        bbox = detection['bbox']
        area = detection['area']
        
        # Calculate size score (larger hazards are more severe)
        image_area = image_shape[0] * image_shape[1]
        size_score = min(area / (image_area * 0.1), 1.0)  # Normalize
        
        # Calculate location score (hazards in center of image are more critical)
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        distance_from_center = np.sqrt(
            ((center_x - image_shape[1]/2) / (image_shape[1]/2))**2 +
            ((center_y - image_shape[0]/2) / (image_shape[0]/2))**2
        )
        location_score = 1 - min(distance_from_center, 1.0)
        
        # Get confidence score
        confidence_score = detection['confidence']
        
        # Weighted severity
        severity = (
            self.size_weight * size_score +
            self.location_weight * location_score +
            self.confidence_weight * confidence_score
        )
        
        return min(max(severity, 0.0), 1.0)  # Clamp to [0, 1]
    
    def get_severity_level(self, severity_score: float) -> str:
        """
        Get severity level label
        
        Args:
            severity_score: Severity score (0-1)
        
        Returns:
            Severity level string
        """
        if severity_score < 0.3:
            return 'LOW'
        elif severity_score < 0.6:
            return 'MEDIUM'
        elif severity_score < 0.8:
            return 'HIGH'
        else:
            return 'CRITICAL'
