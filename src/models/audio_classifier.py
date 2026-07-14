import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple
import librosa
from src.utils.logger import logger

class AudioAnomalyClassifier(nn.Module):
    """CNN-based audio anomaly classifier for vehicle sounds"""
    
    def __init__(self, num_classes: int = 5, input_shape: Tuple = (128, 128)):
        super(AudioAnomalyClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.input_shape = input_shape
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dense layers
        self.fc1 = nn.Linear(128, 256)
        self.relu4 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, num_classes)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # Conv blocks
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        
        # Global average pooling
        x = self.global_avgpool(x)
        x = x.view(x.size(0), -1)
        
        # Dense layers
        x = self.dropout1(self.relu4(self.fc1(x)))
        x = self.dropout2(self.relu5(self.fc2(x)))
        x = self.fc3(x)
        
        return x

class AudioAnalyzer:
    """Audio analysis for vehicle diagnostics"""
    
    def __init__(self, model_path: str, sample_rate: int = 44100, device: str = 'cuda'):
        """
        Initialize audio analyzer
        
        Args:
            model_path: Path to trained model
            sample_rate: Audio sample rate
            device: 'cuda' or 'cpu'
        """
        self.sample_rate = sample_rate
        self.device = device
        
        # Load model
        self.model = AudioAnomalyClassifier(num_classes=5)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        logger.info(f"Loaded audio classifier from {model_path}")
        
        self.class_names = [
            'normal_engine',
            'engine_knock',
            'brake_failure',
            'transmission_issue',
            'suspension_damage'
        ]
    
    def extract_mel_spectrogram(self, audio: np.ndarray, n_mels: int = 128) -> np.ndarray:
        """
        Extract mel-spectrogram features from audio
        
        Args:
            audio: Audio signal
            n_mels: Number of mel bins
        
        Returns:
            Mel-spectrogram
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=n_mels,
            n_fft=2048,
            hop_length=512
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())
        
        return mel_spec_db
    
    def classify_audio(self, audio: np.ndarray) -> Dict:
        """
        Classify audio anomaly
        
        Args:
            audio: Audio signal
        
        Returns:
            Classification results
        """
        # Extract mel-spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Resize to (128, 128)
        mel_spec = np.resize(mel_spec, (128, 128))
        
        # Stack 3 times to create RGB-like input
        mel_spec_rgb = np.stack([mel_spec] * 3, axis=0)
        
        # Convert to tensor
        mel_spec_tensor = torch.from_numpy(mel_spec_rgb).unsqueeze(0).float().to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(mel_spec_tensor)
            probs = torch.softmax(logits, dim=1)
        
        # Get results
        probs_np = probs.cpu().numpy()[0]
        predicted_class = np.argmax(probs_np)
        confidence = float(probs_np[predicted_class])
        
        return {
            'class': self.class_names[predicted_class],
            'class_id': int(predicted_class),
            'confidence': confidence,
            'all_confidences': {name: float(prob) for name, prob in zip(self.class_names, probs_np)}
        }
