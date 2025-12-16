"""
Base classes for ML-based code quality analysis
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
from pathlib import Path
import pickle
import json
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseMLModel(ABC):
    """Base class for all ML models in quality analysis"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the ML model
        
        Args:
            model_path: Path to saved model file. If None, uses default path.
        """
        self.model = None
        self.model_path = model_path
        self.is_trained = False
        self.feature_names = []
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    @abstractmethod
    def extract_features(self, code: str, language: str, **kwargs) -> Dict[str, float]:
        """
        Extract features from code for ML model
        
        Args:
            code: Source code to analyze
            language: Programming language
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of feature names to values
        """
        pass
    
    @abstractmethod
    def predict(self, features: Dict[str, float]) -> Any:
        """
        Make prediction using the model
        
        Args:
            features: Dictionary of feature names to values
            
        Returns:
            Model prediction
        """
        pass
    
    @abstractmethod
    def train(self, training_data: List[Dict[str, Any]], labels: List[Any]) -> None:
        """
        Train the model
        
        Args:
            training_data: List of training examples with features
            labels: List of labels for training examples
        """
        pass
    
    def save_model(self, path: str) -> None:
        """
        Save model to disk
        
        Args:
            path: Path to save model
        """
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'model': self.model,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'metadata': self.get_metadata()
            }
            
            with open(path, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"Model saved to {path}")
        except Exception as e:
            logger.error(f"Error saving model to {path}: {e}")
            raise
    
    def load_model(self, path: str) -> None:
        """
        Load model from disk
        
        Args:
            path: Path to load model from
        """
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.is_trained = model_data['is_trained']
            
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model from {path}: {e}")
            raise
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get model metadata
        
        Returns:
            Dictionary of metadata
        """
        return {
            'model_type': self.__class__.__name__,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names
        }
    
    def _prepare_feature_vector(self, features: Dict[str, float]) -> np.ndarray:
        """
        Convert feature dictionary to numpy array in correct order
        
        Args:
            features: Dictionary of feature names to values
            
        Returns:
            Numpy array of feature values
        """
        if not self.feature_names:
            self.feature_names = sorted(features.keys())
        
        # Ensure all expected features are present
        feature_vector = []
        for name in self.feature_names:
            if name not in features:
                logger.warning(f"Missing feature: {name}, using 0.0")
                feature_vector.append(0.0)
            else:
                feature_vector.append(features[name])
        
        return np.array(feature_vector).reshape(1, -1)

