"""
Architecture Scorer - ML-based microservice architecture quality evaluation

Evaluates architecture quality based on:
- Service coupling metrics
- API design quality
- Dependency complexity
- Naming consistency
- Separation of concerns
"""

from typing import Dict, Any, List, Optional
import numpy as np
import re
from pathlib import Path
from .base import BaseMLModel
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import sklearn
try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    logger.warning("scikit-learn not available. ArchitectureScorer will use fallback mode.")
    SKLEARN_AVAILABLE = False


class ArchitectureScorer(BaseMLModel):
    """
    Gradient Boosting classifier for architecture quality scoring
    
    Evaluates microservice architecture patterns and provides
    recommendations for improvement.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the architecture scorer
        
        Args:
            model_path: Path to saved model file
        """
        super().__init__(model_path)
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        
        if not model_path and SKLEARN_AVAILABLE:
            # Initialize with default model
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
    
    def extract_features(
        self,
        services: List[str],
        features: List[str],
        architecture_config: Dict[str, Any],
        service_outputs: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, float]:
        """
        Extract architecture features
        
        Args:
            services: List of service names
            features: List of features
            architecture_config: Architecture configuration
            service_outputs: Generated service code (optional)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of feature names to values
        """
        arch_features = {}
        
        # Basic metrics
        arch_features['service_count'] = float(len(services))
        arch_features['feature_count'] = float(len(features))
        arch_features['features_per_service'] = float(len(features) / max(len(services), 1))
        
        # Naming consistency
        arch_features['naming_consistency'] = self._evaluate_naming_consistency(services)
        
        # Service granularity
        arch_features['service_granularity'] = self._evaluate_service_granularity(
            len(services), len(features)
        )
        
        # Architecture pattern scores
        arch_features['separation_of_concerns'] = self._evaluate_separation_of_concerns(
            services, features
        )
        
        # Configuration quality
        arch_features['config_completeness'] = self._evaluate_config_completeness(
            architecture_config
        )
        
        # If service outputs available, analyze code quality
        if service_outputs:
            code_metrics = self._analyze_service_code(service_outputs)
            arch_features.update(code_metrics)
        
        return arch_features
    
    def _evaluate_naming_consistency(self, services: List[str]) -> float:
        """Evaluate naming consistency across services"""
        if not services:
            return 0.0
        
        # Check for consistent naming patterns
        patterns = {
            'suffix_service': sum(1 for s in services if s.lower().endswith('service')),
            'suffix_api': sum(1 for s in services if s.lower().endswith('api')),
            'suffix_ms': sum(1 for s in services if s.lower().endswith('ms')),
            'snake_case': sum(1 for s in services if '_' in s and s.islower()),
            'kebab_case': sum(1 for s in services if '-' in s and s.islower()),
            'camel_case': sum(1 for s in services if s[0].islower() and any(c.isupper() for c in s))
        }
        
        # Calculate consistency score
        max_pattern = max(patterns.values())
        consistency = max_pattern / len(services) if services else 0.0
        
        return consistency
    
    def _evaluate_service_granularity(self, service_count: int, feature_count: int) -> float:
        """Evaluate if service granularity is appropriate"""
        if service_count == 0:
            return 0.0
        
        ratio = feature_count / service_count
        
        # Ideal ratio is 2-4 features per service
        if 2 <= ratio <= 4:
            return 1.0
        elif 1 <= ratio < 2 or 4 < ratio <= 6:
            return 0.7
        elif ratio < 1 or ratio > 6:
            return 0.4
        
        return 0.5
    
    def _evaluate_separation_of_concerns(
        self,
        services: List[str],
        features: List[str]
    ) -> float:
        """Evaluate separation of concerns"""
        # Check for domain-specific service names
        domain_keywords = [
            'user', 'auth', 'payment', 'order', 'product', 'inventory',
            'notification', 'email', 'sms', 'analytics', 'report'
        ]
        
        domain_services = sum(
            1 for service in services
            if any(keyword in service.lower() for keyword in domain_keywords)
        )
        
        return domain_services / len(services) if services else 0.0

    def _evaluate_config_completeness(self, config: Dict[str, Any]) -> float:
        """Evaluate architecture configuration completeness"""
        required_fields = ['pattern', 'communication', 'data_management']
        optional_fields = ['security', 'monitoring', 'deployment']

        score = 0.0

        # Check required fields
        for field in required_fields:
            if field in config and config[field]:
                score += 0.5

        # Check optional fields
        for field in optional_fields:
            if field in config and config[field]:
                score += 0.2

        return min(1.0, score)

    def _analyze_service_code(self, service_outputs: Dict[str, Any]) -> Dict[str, float]:
        """Analyze generated service code for quality metrics"""
        metrics = {
            'avg_controller_size': 0.0,
            'avg_service_size': 0.0,
            'avg_model_size': 0.0,
            'code_consistency': 0.0
        }

        if not service_outputs:
            return metrics

        controller_sizes = []
        service_sizes = []
        model_sizes = []

        for service_name, files in service_outputs.items():
            if 'controller' in files:
                controller_sizes.append(len(files['controller'].split('\n')))
            if 'service' in files:
                service_sizes.append(len(files['service'].split('\n')))
            if 'model' in files:
                model_sizes.append(len(files['model'].split('\n')))

        if controller_sizes:
            metrics['avg_controller_size'] = float(np.mean(controller_sizes))
        if service_sizes:
            metrics['avg_service_size'] = float(np.mean(service_sizes))
        if model_sizes:
            metrics['avg_model_size'] = float(np.mean(model_sizes))

        # Calculate consistency (lower variance = higher consistency)
        all_sizes = controller_sizes + service_sizes + model_sizes
        if all_sizes:
            variance = np.var(all_sizes)
            # Normalize variance to 0-1 scale (lower variance = higher score)
            metrics['code_consistency'] = 1.0 / (1.0 + variance / 100.0)

        return metrics

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict architecture quality

        Args:
            features: Dictionary of feature names to values

        Returns:
            Dictionary with architecture quality score and recommendations
        """
        if not SKLEARN_AVAILABLE or not self.is_trained:
            return self._fallback_predict(features)

        try:
            # Prepare feature vector
            X = self._prepare_feature_vector(features)

            # Scale features
            if self.scaler:
                X = self.scaler.transform(X)

            # Get prediction
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]

            return {
                'architecture_score': float(prediction),
                'confidence': float(np.max(probabilities)),
                'quality_level': self._score_to_level(prediction)
            }

        except Exception as e:
            logger.error(f"Error in architecture prediction: {e}")
            return self._fallback_predict(features)

    def _fallback_predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Fallback prediction using rule-based scoring"""
        score = 0.0

        # Service count (3-7 is ideal for microservices)
        service_count = features.get('service_count', 0)
        if 3 <= service_count <= 7:
            score += 25
        elif 2 <= service_count < 3 or 7 < service_count <= 10:
            score += 15
        else:
            score += 5

        # Naming consistency
        naming = features.get('naming_consistency', 0)
        score += naming * 20

        # Service granularity
        granularity = features.get('service_granularity', 0)
        score += granularity * 25

        # Separation of concerns
        separation = features.get('separation_of_concerns', 0)
        score += separation * 20

        # Config completeness
        config = features.get('config_completeness', 0)
        score += config * 10

        return {
            'architecture_score': min(100.0, score),
            'confidence': 0.7,
            'quality_level': self._score_to_level(score),
            'fallback_mode': True
        }

    def _score_to_level(self, score: float) -> str:
        """Convert score to quality level"""
        if score >= 80:
            return 'excellent'
        elif score >= 65:
            return 'good'
        elif score >= 50:
            return 'fair'
        else:
            return 'poor'

    def train(self, training_data: List[Dict[str, Any]], labels: List[float]) -> None:
        """
        Train the architecture scorer

        Args:
            training_data: List of feature dictionaries
            labels: List of architecture quality scores
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn not available. Cannot train model.")
            return

        try:
            # Extract feature names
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

            logger.info(f"Architecture scorer trained on {len(training_data)} examples")

        except Exception as e:
            logger.error(f"Error training architecture scorer: {e}")
            raise

    def generate_recommendations(
        self,
        features: Dict[str, float],
        prediction: Dict[str, Any]
    ) -> List[str]:
        """Generate architecture improvement recommendations"""
        recommendations = []

        # Service count recommendations
        service_count = features.get('service_count', 0)
        if service_count < 3:
            recommendations.append(
                "Consider breaking down into more services for better scalability"
            )
        elif service_count > 10:
            recommendations.append(
                "High service count may increase complexity. Consider consolidating related services"
            )

        # Naming consistency
        naming = features.get('naming_consistency', 0)
        if naming < 0.7:
            recommendations.append(
                "Improve naming consistency across services (use consistent suffixes/patterns)"
            )

        # Service granularity
        granularity = features.get('service_granularity', 0)
        if granularity < 0.5:
            recommendations.append(
                "Review service boundaries - services may be too fine-grained or too coarse"
            )

        # Separation of concerns
        separation = features.get('separation_of_concerns', 0)
        if separation < 0.6:
            recommendations.append(
                "Improve separation of concerns - use domain-driven service names"
            )

        # Config completeness
        config = features.get('config_completeness', 0)
        if config < 0.7:
            recommendations.append(
                "Complete architecture configuration (add security, monitoring, deployment details)"
            )

        return recommendations if recommendations else [
            "Architecture design is well-structured. No major improvements needed."
        ]

    def analyze_architecture(
        self,
        services: List[str],
        features: List[str],
        architecture_config: Dict[str, Any],
        service_outputs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Complete architecture analysis

        Args:
            services: List of service names
            features: List of features
            architecture_config: Architecture configuration
            service_outputs: Generated service code (optional)

        Returns:
            Complete analysis results
        """
        # Extract features
        arch_features = self.extract_features(
            services, features, architecture_config, service_outputs
        )

        # Get prediction
        prediction = self.predict(arch_features)

        # Generate recommendations
        recommendations = self.generate_recommendations(arch_features, prediction)

        return {
            'architecture_score': prediction['architecture_score'],
            'quality_level': prediction['quality_level'],
            'confidence': prediction['confidence'],
            'metrics': {
                'service_count': arch_features.get('service_count', 0),
                'feature_count': arch_features.get('feature_count', 0),
                'naming_consistency': arch_features.get('naming_consistency', 0),
                'service_granularity': arch_features.get('service_granularity', 0),
                'separation_of_concerns': arch_features.get('separation_of_concerns', 0)
            },
            'recommendations': recommendations
        }
