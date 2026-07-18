"""Data loading and preprocessing"""
import cv2
import numpy as np
from typing import List, Tuple
from pathlib import Path
from src.utils.logger import logger

class DataLoader:
    """Load and preprocess image data"""
    
    @staticmethod
    def load_image(image_path: str, target_size: Tuple[int, int] = None) -> np.ndarray:
        """
        Load image from file
        
        Args:
            image_path: Path to image file
            target_size: Target image size (height, width)
        
        Returns:
            Image array
        """
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Cannot read image: {image_path}")
            return None
        
        if target_size:
            image = cv2.resize(image, (target_size[1], target_size[0]))
        
        return image
    
    @staticmethod
    def load_image_batch(image_paths: List[str], target_size: Tuple[int, int] = None) -> List[np.ndarray]:
        """
        Load batch of images
        
        Args:
            image_paths: List of image file paths
            target_size: Target image size
        
        Returns:
            List of image arrays
        """
        images = []
        for path in image_paths:
            img = DataLoader.load_image(path, target_size)
            if img is not None:
                images.append(img)
        return images
    
    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1]
        
        Args:
            image: Input image
        
        Returns:
            Normalized image
        """
        return image.astype(np.float32) / 255.0
    
    @staticmethod
    def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """
        Resize image
        
        Args:
            image: Input image
            size: Target size (height, width)
        
        Returns:
            Resized image
        """
        return cv2.resize(image, (size[1], size[0]))
    
    @staticmethod
    def augment_image(image: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation
        
        Args:
            image: Input image
        
        Returns:
            Augmented image
        """
        # Random flip
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
        
        # Random brightness
        if np.random.rand() > 0.5:
            brightness = np.random.uniform(0.7, 1.3)
            image = cv2.convertScaleAbs(image, alpha=brightness, beta=0)
        
        # Random rotation
        if np.random.rand() > 0.5:
            angle = np.random.randint(-10, 10)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h))
        
        return image
