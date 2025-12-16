"""
Error Predictor - ML-based error-prone pattern detection

Uses Logistic Regression or XGBoost to predict potential errors in code
based on syntax patterns, complexity, and historical error data.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import re
from pathlib import Path
from .base import BaseMLModel
from .metrics_extractor import CodeMetricsExtractor
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import sklearn
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    logger.warning("scikit-learn not available. ErrorPredictor will use fallback mode.")
    SKLEARN_AVAILABLE = False


class ErrorPredictor(BaseMLModel):
    """
    Logistic Regression classifier for error prediction
    
    Predicts probability of errors in different categories:
    - Syntax errors
    - Logic errors
    - Runtime errors
    - Type errors
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the error predictor
        
        Args:
            model_path: Path to saved model file
        """
        super().__init__(model_path)
        self.metrics_extractor = CodeMetricsExtractor()
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.error_categories = ['syntax', 'logic', 'runtime', 'type']
        
        if not model_path and SKLEARN_AVAILABLE:
            # Initialize with default model
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
    
    def extract_features(self, code: str, language: str = 'python', **kwargs) -> Dict[str, float]:
        """
        Extract features for error prediction
        
        Args:
            code: Source code to analyze
            language: Programming language
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of feature names to values
        """
        # Get base metrics
        features = self.metrics_extractor.extract_all_metrics(code, language)
        
        # Add error-specific features
        error_features = self._extract_error_features(code, language)
        features.update(error_features)
        
        return features
    
    def _extract_error_features(self, code: str, language: str) -> Dict[str, float]:
        """Extract features specific to error prediction"""
        features = {}
        
        # Syntax pattern features
        features['unmatched_braces'] = float(self._count_unmatched_braces(code))
        features['unmatched_quotes'] = float(self._count_unmatched_quotes(code))
        features['missing_semicolons'] = float(self._count_missing_semicolons(code, language))
        
        # Variable naming patterns
        features['short_variable_names'] = float(self._count_short_variable_names(code))
        features['inconsistent_naming'] = float(self._check_naming_consistency(code))
        
        # API usage patterns
        features['null_checks'] = float(self._count_null_checks(code, language))
        features['exception_handling'] = float(self._count_exception_handling(code, language))
        
        # Control flow features
        features['unreachable_code'] = float(self._detect_unreachable_code(code))
        features['missing_return'] = float(self._detect_missing_return(code, language))
        
        # Type-related features
        features['type_conversions'] = float(self._count_type_conversions(code, language))
        features['implicit_conversions'] = float(self._count_implicit_conversions(code))
        
        return features
    
    def _count_unmatched_braces(self, code: str) -> int:
        """Count unmatched braces"""
        open_count = code.count('{') + code.count('[') + code.count('(')
        close_count = code.count('}') + code.count(']') + code.count(')')
        return abs(open_count - close_count)
    
    def _count_unmatched_quotes(self, code: str) -> int:
        """Count unmatched quotes"""
        # Remove escaped quotes
        code_clean = re.sub(r'\\.', '', code)
        
        single_quotes = code_clean.count("'")
        double_quotes = code_clean.count('"')
        
        return (single_quotes % 2) + (double_quotes % 2)
    
    def _count_missing_semicolons(self, code: str, language: str) -> int:
        """Count potentially missing semicolons (for languages that require them)"""
        if language.lower() not in ['java', 'javascript', 'c', 'c++', 'c#']:
            return 0
        
        # Simple heuristic: lines that look like statements but don't end with semicolon
        lines = code.split('\n')
        missing = 0
        
        for line in lines:
            line = line.strip()
            if line and not line.endswith((';', '{', '}', ':', '//', '/*', '*/')):
                if re.match(r'^(var|let|const|return|break|continue|throw)\s+', line):
                    missing += 1
        
        return missing
    
    def _count_short_variable_names(self, code: str) -> int:
        """Count very short variable names (potential for confusion)"""
        # Find all identifiers
        identifiers = re.findall(r'\b[a-zA-Z_]\w*\b', code)
        
        # Count single-letter variables (excluding common loop variables)
        short_vars = [v for v in identifiers if len(v) == 1 and v not in ['i', 'j', 'k', 'x', 'y', 'z']]
        
        return len(set(short_vars))
    
    def _check_naming_consistency(self, code: str) -> int:
        """Check for inconsistent naming conventions"""
        identifiers = re.findall(r'\b[a-zA-Z_]\w*\b', code)
        
        # Count different naming styles
        snake_case = sum(1 for i in identifiers if '_' in i and i.islower())
        camel_case = sum(1 for i in identifiers if i[0].islower() and any(c.isupper() for c in i))
        pascal_case = sum(1 for i in identifiers if i[0].isupper() and any(c.isupper() for c in i[1:]))
        
        # Inconsistency score
        styles_used = sum([snake_case > 0, camel_case > 0, pascal_case > 0])
        return max(0, styles_used - 1)  # 0 if consistent, >0 if mixed

    def _count_null_checks(self, code: str, language: str) -> int:
        """Count null/None checks"""
        patterns = {
            'python': r'\bis\s+None\b|\bis\s+not\s+None\b',
            'java': r'==\s*null|!=\s*null',
            'javascript': r'===\s*null|!==\s*null|==\s*undefined|!=\s*undefined',
        }

        pattern = patterns.get(language.lower(), patterns['python'])
        return len(re.findall(pattern, code))

    def _count_exception_handling(self, code: str, language: str) -> int:
        """Count exception handling blocks"""
        patterns = {
            'python': r'\btry\s*:',
            'java': r'\btry\s*\{',
            'javascript': r'\btry\s*\{',
        }

        pattern = patterns.get(language.lower(), patterns['python'])
        return len(re.findall(pattern, code))

    def _detect_unreachable_code(self, code: str) -> int:
        """Detect potentially unreachable code"""
        lines = code.split('\n')
        unreachable = 0

        for i, line in enumerate(lines):
            if re.search(r'\breturn\b', line):
                # Check if there's code after return in the same block
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line and not next_line.startswith(('#', '//', '/*', '}', 'def', 'class')):
                        unreachable += 1

        return unreachable

    def _detect_missing_return(self, code: str, language: str) -> int:
        """Detect functions that might be missing return statements"""
        # Find function definitions
        patterns = {
            'python': r'def\s+\w+\s*\([^)]*\)\s*:',
            'java': r'(?:public|private|protected)?\s*\w+\s+\w+\s*\([^)]*\)\s*\{',
            'javascript': r'function\s+\w+\s*\([^)]*\)\s*\{',
        }

        pattern = patterns.get(language.lower(), patterns['python'])
        functions = re.findall(pattern, code)

        # Count functions without return statements (simplified)
        missing = 0
        for func in functions:
            # Check if function has return statement
            if 'return' not in code[code.find(func):]:
                missing += 1

        return missing

    def _count_type_conversions(self, code: str, language: str) -> int:
        """Count explicit type conversions"""
        patterns = {
            'python': r'\b(?:int|str|float|bool|list|dict|tuple)\s*\(',
            'java': r'\(\s*(?:int|String|float|double|boolean)\s*\)',
            'javascript': r'\b(?:Number|String|Boolean|Array)\s*\(',
        }

        pattern = patterns.get(language.lower(), patterns['python'])
        return len(re.findall(pattern, code))

    def _count_implicit_conversions(self, code: str) -> int:
        """Count potential implicit type conversions"""
        # Look for mixed type operations
        mixed_ops = re.findall(r'["\'].*?["\'][\s]*[+\-*/][\s]*\d+|\d+[\s]*[+\-*/][\s]*["\'].*?["\']', code)
        return len(mixed_ops)

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict error probability

        Args:
            features: Dictionary of feature names to values

        Returns:
            Dictionary with error predictions and probabilities
        """
        if not SKLEARN_AVAILABLE or not self.is_trained:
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

            return {
                'has_errors': bool(prediction),
                'error_probability': float(probabilities[1] if len(probabilities) > 1 else probabilities[0]),
                'confidence': float(np.max(probabilities)),
                'risk_level': self._get_risk_level(probabilities[1] if len(probabilities) > 1 else 0)
            }

        except Exception as e:
            logger.error(f"Error in error prediction: {e}")
            return self._fallback_predict(features)

    def _fallback_predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Fallback prediction using rule-based heuristics"""
        # Calculate error score based on features
        error_score = 0.0

        # Check for obvious issues
        if features.get('unmatched_braces', 0) > 0:
            error_score += 0.3
        if features.get('unmatched_quotes', 0) > 0:
            error_score += 0.3
        if features.get('missing_semicolons', 0) > 0:
            error_score += 0.2
        if features.get('cyclomatic_complexity', 0) > 15:
            error_score += 0.2
        if features.get('max_nesting_depth', 0) > 5:
            error_score += 0.15

        error_probability = min(1.0, error_score)

        return {
            'has_errors': error_probability > 0.5,
            'error_probability': error_probability,
            'confidence': 0.6,
            'risk_level': self._get_risk_level(error_probability),
            'fallback_mode': True
        }

    def _get_risk_level(self, probability: float) -> str:
        """Convert probability to risk level"""
        if probability >= 0.7:
            return 'high'
        elif probability >= 0.4:
            return 'medium'
        else:
            return 'low'

    def train(self, training_data: List[Dict[str, Any]], labels: List[int]) -> None:
        """
        Train the error predictor

        Args:
            training_data: List of feature dictionaries
            labels: List of binary labels (1 = has errors, 0 = no errors)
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

            logger.info(f"Error predictor trained on {len(training_data)} examples")

        except Exception as e:
            logger.error(f"Error training error predictor: {e}")
            raise

    def identify_high_risk_areas(self, code: str, language: str = 'python') -> List[Dict[str, Any]]:
        """
        Identify high-risk code sections

        Args:
            code: Source code to analyze
            language: Programming language

        Returns:
            List of high-risk areas with details
        """
        features = self.extract_features(code, language)
        prediction = self.predict(features)

        risk_areas = []

        # Check for specific issues
        if features.get('unmatched_braces', 0) > 0:
            risk_areas.append({
                'type': 'syntax',
                'severity': 'high',
                'message': 'Unmatched braces detected',
                'count': int(features['unmatched_braces'])
            })

        if features.get('unmatched_quotes', 0) > 0:
            risk_areas.append({
                'type': 'syntax',
                'severity': 'high',
                'message': 'Unmatched quotes detected',
                'count': int(features['unmatched_quotes'])
            })

        if features.get('cyclomatic_complexity', 0) > 15:
            risk_areas.append({
                'type': 'logic',
                'severity': 'medium',
                'message': f"High complexity ({features['cyclomatic_complexity']:.1f})",
                'suggestion': 'Break down complex logic into smaller functions'
            })

        if features.get('max_nesting_depth', 0) > 5:
            risk_areas.append({
                'type': 'logic',
                'severity': 'medium',
                'message': f"Deep nesting ({int(features['max_nesting_depth'])} levels)",
                'suggestion': 'Reduce nesting depth to improve readability'
            })

        if features.get('null_checks', 0) == 0 and features.get('code_lines', 0) > 20:
            risk_areas.append({
                'type': 'runtime',
                'severity': 'low',
                'message': 'No null checks found',
                'suggestion': 'Add null/None checks for robustness'
            })

        if features.get('exception_handling', 0) == 0 and features.get('code_lines', 0) > 30:
            risk_areas.append({
                'type': 'runtime',
                'severity': 'medium',
                'message': 'No exception handling found',
                'suggestion': 'Add try-catch blocks for error handling'
            })

        return risk_areas

    def analyze_code(self, code: str, language: str = 'python') -> Dict[str, Any]:
        """
        Complete error analysis

        Args:
            code: Source code to analyze
            language: Programming language

        Returns:
            Complete analysis results
        """
        features = self.extract_features(code, language)
        prediction = self.predict(features)
        risk_areas = self.identify_high_risk_areas(code, language)

        return {
            'error_prediction': prediction,
            'risk_areas': risk_areas,
            'error_features': {
                'unmatched_braces': features.get('unmatched_braces', 0),
                'unmatched_quotes': features.get('unmatched_quotes', 0),
                'missing_semicolons': features.get('missing_semicolons', 0),
                'null_checks': features.get('null_checks', 0),
                'exception_handling': features.get('exception_handling', 0)
            },
            'recommendations': [area['message'] for area in risk_areas]
        }
