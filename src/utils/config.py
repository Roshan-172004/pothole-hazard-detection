import yaml
from pathlib import Path
from typing import Dict, Any
import os

class Config:
    """Load and manage configuration from YAML files"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.model_config = self._load_yaml(self.config_dir / "model_config.yaml")
        self.training_config = self._load_yaml(self.config_dir / "training_config.yaml")
    
    @staticmethod
    def _load_yaml(file_path: Path) -> Dict[str, Any]:
        """Load YAML configuration file"""
        if not file_path.exists():
            raise FileNotFoundError(f"Config file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get_model_config(self, key: str = None):
        """Get model configuration"""
        if key:
            return self.model_config.get(key)
        return self.model_config
    
    def get_training_config(self, key: str = None):
        """Get training configuration"""
        if key:
            return self.training_config.get(key)
        return self.training_config
    
    @property
    def yolo_classes(self) -> list:
        """Get YOLO class names"""
        return self.model_config['yolo']['classes']
    
    @property
    def audio_classes(self) -> list:
        """Get audio classifier class names"""
        return self.model_config['audio']['classes']
    
    @property
    def device(self) -> str:
        """Get device (cuda or cpu)"""
        return self.model_config['yolo']['device']
