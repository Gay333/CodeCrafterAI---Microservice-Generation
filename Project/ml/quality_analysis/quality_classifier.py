"""
Quality Classifier - ML-based code quality scoring using Random Forest

This classifier uses traditional ML (Random Forest) to predict code quality scores
based on extracted metrics. It provides fast, cost-effective quality assessment
that complements LLM-based analysis.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from pathlib import Path
from .base import BaseMLModel
from .metrics_extractor import CodeMetricsExtractor
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import sklearn, but make it optional
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    logger.warning("scikit-learn not available. QualityClassifier will use fallback mode.")
    SKLEARN_AVAILABLE = False


class QualityClassifier(BaseMLModel):
    """
    Random Forest classifier for code quality prediction
    
    Quality Categories:
    - Excellent: 85-100
    - Good: 70-84
    - Fair: 50-69
    - Poor: 0-49
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the quality classifier
        
        Args:
            model_path: Path to saved model file
        """
        super().__init__(model_path)
        self.metrics_extractor = CodeMetricsExtractor()
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.quality_thresholds = {
            'excellent': 85,
            'good': 70,
            'fair': 50,
            'poor': 0
        }
        
        if not model_path and SKLEARN_AVAILABLE:
            # Initialize with default model
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
    
    def extract_features(self, code: str, language: str = 'python', **kwargs) -> Dict[str, float]:
        """
        Extract features from code for quality classification
        
        Args:
            code: Source code to analyze
            language: Programming language
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of feature names to values
        """
        return self.metrics_extractor.extract_all_metrics(code, language)
    
    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict code quality
        
        Args:
            features: Dictionary of feature names to values
            
        Returns:
            Dictionary with quality score, category, and confidence
        """
        if not SKLEARN_AVAILABLE or not self.is_trained:
            # Fallback to rule-based scoring
            return self._fallback_predict(features)
        
        try:
            # Prepare feature vector
            X = self._prepare_feature_vector(features)
            
            # Scale features
            if self.scaler:
                X = self.scaler.transform(X)
            
            # Get prediction and probability
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            confidence = float(np.max(probabilities))
            
            # Convert prediction to quality score
            quality_score = self._category_to_score(prediction)
            
            return {
                'quality_score': quality_score,
                'quality_category': prediction,
                'confidence': confidence,
                'probabilities': {
                    cat: float(prob) 
                    for cat, prob in zip(self.model.classes_, probabilities)
                }
            }
            
        except Exception as e:
            logger.error(f"Error in quality prediction: {e}")
            return self._fallback_predict(features)
    
    def _fallback_predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Fallback prediction using rule-based scoring
        
        Args:
            features: Dictionary of feature names to values
            
        Returns:
            Dictionary with quality score and category
        """
        # Use maintainability index as primary score
        quality_score = self.metrics_extractor.get_quality_score(features)
        quality_category = self._score_to_category(quality_score)
        
        return {
            'quality_score': quality_score,
            'quality_category': quality_category,
            'confidence': 0.7,  # Default confidence for rule-based
            'probabilities': {quality_category: 1.0},
            'fallback_mode': True
        }
    
    def train(self, training_data: List[Dict[str, Any]], labels: List[str]) -> None:
        """
        Train the quality classifier
        
        Args:
            training_data: List of feature dictionaries
            labels: List of quality categories ('excellent', 'good', 'fair', 'poor')
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn not available. Cannot train model.")
            return
        
        try:
            # Extract feature names from first example
            if training_data:
                self.feature_names = sorted(training_data[0].keys())
            
            # Prepare training data
            X = np.array([
                [example.get(name, 0.0) for name in self.feature_names]
                for example in training_data
            ])
            y = np.array(labels)
            
            # Scale features
            if self.scaler:
                X = self.scaler.fit_transform(X)
            
            # Train model
            self.model.fit(X, y)
            self.is_trained = True
            
            logger.info(f"Quality classifier trained on {len(training_data)} examples")

        except Exception as e:
            logger.error(f"Error training quality classifier: {e}")
            raise

    def _score_to_category(self, score: float) -> str:
        """
        Convert numeric score to quality category

        Args:
            score: Quality score (0-100)

        Returns:
            Quality category string
        """
        if score >= self.quality_thresholds['excellent']:
            return 'excellent'
        elif score >= self.quality_thresholds['good']:
            return 'good'
        elif score >= self.quality_thresholds['fair']:
            return 'fair'
        else:
            return 'poor'

    def _category_to_score(self, category: str) -> float:
        """
        Convert quality category to representative score

        Args:
            category: Quality category string

        Returns:
            Representative quality score
        """
        category_scores = {
            'excellent': 92.5,
            'good': 77.5,
            'fair': 60.0,
            'poor': 35.0
        }
        return category_scores.get(category, 50.0)

    def generate_suggestions(self, features: Dict[str, float], prediction: Dict[str, Any]) -> List[str]:
        """
        Generate specific improvement suggestions based on metrics

        Args:
            features: Extracted code metrics
            prediction: Quality prediction results

        Returns:
            List of improvement suggestions
        """
        suggestions = []

        # Check cyclomatic complexity
        complexity = features.get('cyclomatic_complexity', 0)
        if complexity > 10:
            suggestions.append(f"High cyclomatic complexity ({complexity:.1f}). Consider breaking down complex functions.")

        # Check nesting depth
        max_nesting = features.get('max_nesting_depth', 0)
        if max_nesting > 4:
            suggestions.append(f"Deep nesting detected ({max_nesting} levels). Refactor to reduce nesting depth.")

        # Check function length
        avg_func_length = features.get('avg_function_length', 0)
        if avg_func_length > 50:
            suggestions.append(f"Long functions detected (avg {avg_func_length:.1f} lines). Break into smaller functions.")

        # Check comment ratio
        comment_ratio = features.get('comment_ratio', 0)
        if comment_ratio < 0.1:
            suggestions.append(f"Low comment ratio ({comment_ratio*100:.1f}%). Add more documentation.")

        # Check maintainability index
        mi = features.get('maintainability_index', 50)
        if mi < 50:
            suggestions.append(f"Low maintainability index ({mi:.1f}). Focus on simplifying code structure.")

        # Check Halstead metrics
        halstead_difficulty = features.get('halstead_difficulty', 0)
        if halstead_difficulty > 30:
            suggestions.append(f"High code difficulty ({halstead_difficulty:.1f}). Simplify logic and reduce operator usage.")

        # Check code smells
        functions_per_class = features.get('functions_per_class', 0)
        if functions_per_class > 20:
            suggestions.append(f"Possible God Class detected ({functions_per_class:.0f} methods/class). Consider splitting classes.")

        return suggestions if suggestions else ["Code quality is good. No major issues detected."]

    def analyze_code(self, code: str, language: str = 'python') -> Dict[str, Any]:
        """
        Complete code quality analysis

        Args:
            code: Source code to analyze
            language: Programming language

        Returns:
            Complete analysis results with metrics, prediction, and suggestions
        """
        # Extract features
        features = self.extract_features(code, language)

        # Get prediction
        prediction = self.predict(features)

        # Generate suggestions
        suggestions = self.generate_suggestions(features, prediction)

        return {
            'metrics': features,
            'quality_score': prediction['quality_score'],
            'quality_category': prediction['quality_category'],
            'confidence': prediction['confidence'],
            'suggestions': suggestions,
            'key_metrics': {
                'maintainability_index': features.get('maintainability_index', 0),
                'cyclomatic_complexity': features.get('cyclomatic_complexity', 0),
                'code_lines': features.get('code_lines', 0),
                'comment_ratio': features.get('comment_ratio', 0)
            }
        }
