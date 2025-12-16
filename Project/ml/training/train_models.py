"""
Model Training Scripts

Train ML models for code quality analysis:
- Quality Classifier (Random Forest)
- Error Predictor (Logistic Regression)
- Architecture Scorer (Gradient Boosting)
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Dict
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import ML components
try:
    from ml.quality_analysis import QualityClassifier, ErrorPredictor, ArchitectureScorer
    from ml.training.data_collector import TrainingDataCollector
    ML_AVAILABLE = True
except ImportError as e:
    ML_AVAILABLE = False
    logger.error(f"ML components not available: {e}")


def train_quality_classifier(
    data_dir: str = "Project/ml/data",
    model_path: str = "Project/ml/models/quality_classifier.pkl",
    min_samples: int = 10
) -> bool:
    """
    Train the quality classifier
    
    Args:
        data_dir: Directory containing training data
        model_path: Path to save trained model
        min_samples: Minimum number of samples required
        
    Returns:
        True if training successful, False otherwise
    """
    if not ML_AVAILABLE:
        logger.error("ML components not available")
        return False
    
    try:
        logger.info("Training Quality Classifier...")
        
        # Load training data
        collector = TrainingDataCollector(data_dir)
        features_list, labels_list = collector.prepare_quality_training_data()
        
        if len(features_list) < min_samples:
            logger.warning(f"Insufficient training data: {len(features_list)} samples (minimum: {min_samples})")
            logger.info("Using pre-configured model with default parameters")
            return False
        
        # Train model
        classifier = QualityClassifier()
        classifier.train(features_list, labels_list)
        
        # Save model
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        classifier.save_model(model_path)
        
        logger.info(f"Quality classifier trained successfully with {len(features_list)} samples")
        logger.info(f"Model saved to: {model_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error training quality classifier: {e}")
        return False


def train_error_predictor(
    data_dir: str = "Project/ml/data",
    model_path: str = "Project/ml/models/error_predictor.pkl",
    min_samples: int = 10
) -> bool:
    """
    Train the error predictor
    
    Args:
        data_dir: Directory containing training data
        model_path: Path to save trained model
        min_samples: Minimum number of samples required
        
    Returns:
        True if training successful, False otherwise
    """
    if not ML_AVAILABLE:
        logger.error("ML components not available")
        return False
    
    try:
        logger.info("Training Error Predictor...")
        
        # Load training data
        collector = TrainingDataCollector(data_dir)
        features_list, labels_list = collector.prepare_error_training_data()
        
        if len(features_list) < min_samples:
            logger.warning(f"Insufficient training data: {len(features_list)} samples (minimum: {min_samples})")
            logger.info("Using pre-configured model with default parameters")
            return False
        
        # Train model
        predictor = ErrorPredictor()
        predictor.train(features_list, labels_list)
        
        # Save model
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        predictor.save_model(model_path)
        
        logger.info(f"Error predictor trained successfully with {len(features_list)} samples")
        logger.info(f"Model saved to: {model_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error training error predictor: {e}")
        return False


def train_architecture_scorer(
    data_dir: str = "Project/ml/data",
    model_path: str = "Project/ml/models/architecture_scorer.pkl",
    min_samples: int = 10
) -> bool:
    """
    Train the architecture scorer
    
    Args:
        data_dir: Directory containing training data
        model_path: Path to save trained model
        min_samples: Minimum number of samples required
        
    Returns:
        True if training successful, False otherwise
    """
    if not ML_AVAILABLE:
        logger.error("ML components not available")
        return False
    
    try:
        logger.info("Training Architecture Scorer...")
        
        # Load training data
        collector = TrainingDataCollector(data_dir)
        features_list, labels_list = collector.prepare_architecture_training_data()
        
        if len(features_list) < min_samples:
            logger.warning(f"Insufficient training data: {len(features_list)} samples (minimum: {min_samples})")
            logger.info("Using pre-configured model with default parameters")
            return False
        
        # Train model
        scorer = ArchitectureScorer()
        scorer.train(features_list, labels_list)
        
        # Save model
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        scorer.save_model(model_path)
        
        logger.info(f"Architecture scorer trained successfully with {len(features_list)} samples")
        logger.info(f"Model saved to: {model_path}")
        
        return True

    except Exception as e:
        logger.error(f"Error training architecture scorer: {e}")
        return False


def train_all_models(
    data_dir: str = "Project/ml/data",
    models_dir: str = "Project/ml/models",
    min_samples: int = 10
) -> Dict[str, bool]:
    """
    Train all ML models

    Args:
        data_dir: Directory containing training data
        models_dir: Directory to save trained models
        min_samples: Minimum number of samples required

    Returns:
        Dictionary with training results for each model
    """
    results = {}

    # Show data statistics
    if ML_AVAILABLE:
        collector = TrainingDataCollector(data_dir)
        stats = collector.get_statistics()
        logger.info("Training Data Statistics:")
        logger.info(f"  Quality samples: {stats['quality_samples']}")
        logger.info(f"  Error samples: {stats['error_samples']}")
        logger.info(f"  Architecture samples: {stats['architecture_samples']}")
        logger.info(f"  Total samples: {stats['total_samples']}")

    # Train quality classifier
    results['quality_classifier'] = train_quality_classifier(
        data_dir,
        f"{models_dir}/quality_classifier.pkl",
        min_samples
    )

    # Train error predictor
    results['error_predictor'] = train_error_predictor(
        data_dir,
        f"{models_dir}/error_predictor.pkl",
        min_samples
    )

    # Train architecture scorer
    results['architecture_scorer'] = train_architecture_scorer(
        data_dir,
        f"{models_dir}/architecture_scorer.pkl",
        min_samples
    )

    # Summary
    logger.info("\n" + "="*50)
    logger.info("Training Summary:")
    for model_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED/SKIPPED"
        logger.info(f"  {model_name}: {status}")
    logger.info("="*50)

    return results


def collect_langsmith_data(
    project_name: str = "default",
    limit: int = 100,
    data_dir: str = "Project/ml/data"
) -> int:
    """
    Collect training data from LangSmith traces

    Args:
        project_name: LangSmith project name
        limit: Maximum number of traces to collect
        data_dir: Directory to save collected data

    Returns:
        Number of traces collected
    """
    if not ML_AVAILABLE:
        logger.error("ML components not available")
        return 0

    try:
        logger.info(f"Collecting data from LangSmith project: {project_name}")

        collector = TrainingDataCollector(data_dir)
        traces = collector.collect_from_langsmith_traces(project_name, limit)

        logger.info(f"Collected {len(traces)} traces from LangSmith")
        return len(traces)

    except Exception as e:
        logger.error(f"Error collecting LangSmith data: {e}")
        return 0


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Train ML models for code quality analysis"
    )

    parser.add_argument(
        '--mode',
        choices=['all', 'quality', 'error', 'architecture', 'collect'],
        default='all',
        help='Training mode (default: all)'
    )

    parser.add_argument(
        '--data-dir',
        default='Project/ml/data',
        help='Directory containing training data (default: Project/ml/data)'
    )

    parser.add_argument(
        '--models-dir',
        default='Project/ml/models',
        help='Directory to save trained models (default: Project/ml/models)'
    )

    parser.add_argument(
        '--min-samples',
        type=int,
        default=10,
        help='Minimum number of samples required for training (default: 10)'
    )

    parser.add_argument(
        '--langsmith-project',
        default='default',
        help='LangSmith project name for data collection (default: default)'
    )

    parser.add_argument(
        '--langsmith-limit',
        type=int,
        default=100,
        help='Maximum number of LangSmith traces to collect (default: 100)'
    )

    args = parser.parse_args()

    if not ML_AVAILABLE:
        logger.error("ML components not available. Please install required dependencies.")
        logger.error("Run: pip install scikit-learn numpy")
        sys.exit(1)

    # Execute based on mode
    if args.mode == 'collect':
        count = collect_langsmith_data(
            args.langsmith_project,
            args.langsmith_limit,
            args.data_dir
        )
        logger.info(f"Data collection complete. Collected {count} traces.")

    elif args.mode == 'all':
        results = train_all_models(args.data_dir, args.models_dir, args.min_samples)
        success_count = sum(1 for v in results.values() if v)
        logger.info(f"\nTraining complete: {success_count}/{len(results)} models trained successfully")

    elif args.mode == 'quality':
        success = train_quality_classifier(
            args.data_dir,
            f"{args.models_dir}/quality_classifier.pkl",
            args.min_samples
        )
        sys.exit(0 if success else 1)

    elif args.mode == 'error':
        success = train_error_predictor(
            args.data_dir,
            f"{args.models_dir}/error_predictor.pkl",
            args.min_samples
        )
        sys.exit(0 if success else 1)

    elif args.mode == 'architecture':
        success = train_architecture_scorer(
            args.data_dir,
            f"{args.models_dir}/architecture_scorer.pkl",
            args.min_samples
        )
        sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
