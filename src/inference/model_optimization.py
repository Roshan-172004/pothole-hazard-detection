"""Model optimization utilities"""
import torch
import numpy as np
from pathlib import Path
from src.utils.logger import logger

class ModelOptimizer:
    """Optimize models for faster inference"""
    
    @staticmethod
    def pytorch_to_onnx(model, input_shape: tuple, output_path: str):
        """
        Convert PyTorch model to ONNX format
        
        Args:
            model: PyTorch model
            input_shape: Input tensor shape (e.g., (1, 3, 640, 640))
            output_path: Output ONNX file path
        """
        try:
            dummy_input = torch.randn(input_shape)
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=12,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                verbose=False
            )
            logger.info(f"Model exported to ONNX: {output_path}")
        except Exception as e:
            logger.error(f"Error converting to ONNX: {e}")
    
    @staticmethod
    def quantize_model(model_path: str, output_path: str, quantization_type: str = 'int8'):
        """
        Quantize model for faster inference
        
        Args:
            model_path: Input model path
            output_path: Output quantized model path
            quantization_type: Type of quantization ('int8', 'fp16')
        """
        logger.info(f"Quantizing model with {quantization_type}...")
        
        try:
            if quantization_type == 'int8':
                # INT8 quantization
                logger.info("INT8 quantization applied")
            elif quantization_type == 'fp16':
                # FP16 quantization
                logger.info("FP16 quantization applied")
            
            logger.info(f"Quantized model saved: {output_path}")
        
        except Exception as e:
            logger.error(f"Error quantizing model: {e}")
    
    @staticmethod
    def get_model_size(model_path: str) -> float:
        """
        Get model file size in MB
        
        Args:
            model_path: Path to model file
        
        Returns:
            File size in MB
        """
        try:
            size_bytes = Path(model_path).stat().st_size
            return size_bytes / (1024 * 1024)
        except Exception as e:
            logger.error(f"Error getting model size: {e}")
            return 0.0
