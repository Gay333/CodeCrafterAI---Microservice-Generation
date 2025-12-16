"""
Example: Using ML-based Code Quality Analysis

This example demonstrates how to use the ML components for code quality analysis.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from ml.quality_analysis import (
    CodeMetricsExtractor,
    QualityClassifier,
    ErrorPredictor,
    ArchitectureScorer
)


def example_code_quality_analysis():
    """Example: Analyze code quality"""
    print("="*60)
    print("Example 1: Code Quality Analysis")
    print("="*60)
    
    # Sample code to analyze
    sample_code = '''
def calculate_total(items):
    total = 0
    for item in items:
        if item is not None:
            total += item.price
    return total

class ShoppingCart:
    def __init__(self):
        self.items = []
    
    def add_item(self, item):
        """Add item to cart"""
        if item:
            self.items.append(item)
    
    def get_total(self):
        """Calculate total price"""
        return calculate_total(self.items)
'''
    
    # Analyze code quality
    classifier = QualityClassifier()
    analysis = classifier.analyze_code(sample_code, language='python')
    
    print(f"\nQuality Score: {analysis['quality_score']:.1f}/100")
    print(f"Quality Category: {analysis['quality_category']}")
    print(f"Confidence: {analysis['confidence']:.2f}")
    
    print("\nKey Metrics:")
    for metric, value in analysis['key_metrics'].items():
        print(f"  {metric}: {value:.2f}")
    
    print("\nSuggestions:")
    for i, suggestion in enumerate(analysis['suggestions'], 1):
        print(f"  {i}. {suggestion}")


def example_error_prediction():
    """Example: Predict errors in code"""
    print("\n" + "="*60)
    print("Example 2: Error Prediction")
    print("="*60)
    
    # Sample code with potential issues
    sample_code = '''
def process_data(data):
    result = []
    for item in data:
        value = item['value']  # No null check
        result.append(value * 2
    return result  # Missing closing parenthesis

def calculate(x, y):
    return x / y  # No zero division check
'''
    
    # Predict errors
    predictor = ErrorPredictor()
    prediction = predictor.analyze_code(sample_code, language='python')
    
    print(f"\nError Probability: {prediction['error_prediction']['error_probability']:.2f}")
    print(f"Risk Level: {prediction['error_prediction']['risk_level']}")
    print(f"Has Errors: {prediction['error_prediction']['has_errors']}")
    
    print("\nRisk Areas:")
    for i, area in enumerate(prediction['risk_areas'], 1):
        print(f"  {i}. [{area['severity'].upper()}] {area['type']}: {area['message']}")
        if 'suggestion' in area:
            print(f"     Suggestion: {area['suggestion']}")
    
    print("\nError Features:")
    for feature, value in prediction['error_features'].items():
        if value > 0:
            print(f"  {feature}: {value}")


def example_architecture_scoring():
    """Example: Score microservice architecture"""
    print("\n" + "="*60)
    print("Example 3: Architecture Scoring")
    print("="*60)
    
    # Sample architecture
    services = [
        'user-service',
        'auth-service',
        'payment-service',
        'order-service',
        'notification-service'
    ]
    
    features = [
        'user-management',
        'authentication',
        'authorization',
        'payment-processing',
        'order-management',
        'email-notifications',
        'sms-notifications'
    ]
    
    architecture_config = {
        'pattern': 'microservices',
        'communication': 'REST',
        'data_management': 'database-per-service',
        'security': 'JWT',
        'monitoring': 'prometheus'
    }
    
    # Score architecture
    scorer = ArchitectureScorer()
    analysis = scorer.analyze_architecture(
        services, features, architecture_config
    )
    
    print(f"\nArchitecture Score: {analysis['architecture_score']:.1f}/100")
    print(f"Quality Level: {analysis['quality_level']}")
    print(f"Confidence: {analysis['confidence']:.2f}")
    
    print("\nMetrics:")
    for metric, value in analysis['metrics'].items():
        print(f"  {metric}: {value:.2f}")
    
    print("\nRecommendations:")
    for i, recommendation in enumerate(analysis['recommendations'], 1):
        print(f"  {i}. {recommendation}")


def example_metrics_extraction():
    """Example: Extract code metrics"""
    print("\n" + "="*60)
    print("Example 4: Code Metrics Extraction")
    print("="*60)
    
    sample_code = '''
def complex_function(a, b, c):
    if a > 0:
        if b > 0:
            if c > 0:
                return a + b + c
            else:
                return a + b
        else:
            return a
    else:
        return 0
'''
    
    # Extract metrics
    extractor = CodeMetricsExtractor()
    metrics = extractor.extract_all_metrics(sample_code, language='python')
    
    print("\nExtracted Metrics:")
    print(f"  Lines of Code: {metrics['code_lines']:.0f}")
    print(f"  Cyclomatic Complexity: {metrics['cyclomatic_complexity']:.0f}")
    print(f"  Max Nesting Depth: {metrics['max_nesting_depth']:.0f}")
    print(f"  Maintainability Index: {metrics['maintainability_index']:.1f}")
    print(f"  Halstead Volume: {metrics['halstead_volume']:.1f}")
    print(f"  Comment Ratio: {metrics['comment_ratio']:.2%}")
    
    # Calculate quality score
    quality_score = extractor.get_quality_score(metrics)
    print(f"\nOverall Quality Score: {quality_score:.1f}/100")


if __name__ == '__main__':
    print("\nML-Based Code Quality Analysis Examples\n")
    
    try:
        example_code_quality_analysis()
        example_error_prediction()
        example_architecture_scoring()
        example_metrics_extraction()
        
        print("\n" + "="*60)
        print("All examples completed successfully!")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()

