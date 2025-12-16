"""
Training Data Collection System

Collects and prepares training data from:
- Generated code and quality scores
- LangSmith traces showing iteration patterns
- User feedback and corrections
"""

import json
import os
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import LangSmith
try:
    from langsmith import Client
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    logger.warning("LangSmith not available. Cannot collect trace data.")


class TrainingDataCollector:
    """Collect and prepare training data for ML models"""
    
    def __init__(self, data_dir: str = "Project/ml/data"):
        """
        Initialize the data collector
        
        Args:
            data_dir: Directory to store collected data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.data_dir / "quality").mkdir(exist_ok=True)
        (self.data_dir / "errors").mkdir(exist_ok=True)
        (self.data_dir / "architecture").mkdir(exist_ok=True)
        (self.data_dir / "traces").mkdir(exist_ok=True)
        
        self.langsmith_client = Client() if LANGSMITH_AVAILABLE else None
    
    def collect_code_quality_data(
        self,
        code: str,
        language: str,
        quality_score: float,
        metrics: Dict[str, float],
        user_feedback: Optional[str] = None,
        iteration_count: int = 0
    ) -> str:
        """
        Collect code quality training data
        
        Args:
            code: Source code
            language: Programming language
            quality_score: Quality score (0-100)
            metrics: Extracted code metrics
            user_feedback: Optional user feedback
            iteration_count: Number of iterations to reach this quality
            
        Returns:
            Path to saved data file
        """
        data = {
            'timestamp': datetime.now().isoformat(),
            'code': code,
            'language': language,
            'quality_score': quality_score,
            'quality_category': self._score_to_category(quality_score),
            'metrics': metrics,
            'user_feedback': user_feedback,
            'iteration_count': iteration_count
        }
        
        # Save to file
        filename = f"quality_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = self.data_dir / "quality" / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Collected quality data: {filepath}")
        return str(filepath)
    
    def collect_error_data(
        self,
        code: str,
        language: str,
        has_errors: bool,
        error_types: List[str],
        error_features: Dict[str, float],
        fixed_code: Optional[str] = None
    ) -> str:
        """
        Collect error prediction training data
        
        Args:
            code: Source code
            language: Programming language
            has_errors: Whether code has errors
            error_types: List of error types found
            error_features: Extracted error-related features
            fixed_code: Fixed version of code (if available)
            
        Returns:
            Path to saved data file
        """
        data = {
            'timestamp': datetime.now().isoformat(),
            'code': code,
            'language': language,
            'has_errors': has_errors,
            'error_types': error_types,
            'error_features': error_features,
            'fixed_code': fixed_code
        }
        
        filename = f"error_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = self.data_dir / "errors" / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Collected error data: {filepath}")
        return str(filepath)
    
    def collect_architecture_data(
        self,
        services: List[str],
        features: List[str],
        architecture_config: Dict[str, Any],
        architecture_score: float,
        architecture_features: Dict[str, float],
        user_rating: Optional[int] = None
    ) -> str:
        """
        Collect architecture quality training data
        
        Args:
            services: List of service names
            features: List of features
            architecture_config: Architecture configuration
            architecture_score: Architecture quality score
            architecture_features: Extracted architecture features
            user_rating: Optional user rating (1-5)
            
        Returns:
            Path to saved data file
        """
        data = {
            'timestamp': datetime.now().isoformat(),
            'services': services,
            'features': features,
            'architecture_config': architecture_config,
            'architecture_score': architecture_score,
            'architecture_features': architecture_features,
            'user_rating': user_rating
        }
        
        filename = f"arch_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = self.data_dir / "architecture" / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Collected architecture data: {filepath}")
        return str(filepath)

    def collect_from_langsmith_traces(
        self,
        project_name: str = "default",
        limit: int = 100
    ) -> List[str]:
        """
        Collect training data from LangSmith traces

        Args:
            project_name: LangSmith project name
            limit: Maximum number of traces to collect

        Returns:
            List of paths to saved data files
        """
        if not self.langsmith_client:
            logger.warning("LangSmith client not available")
            return []

        saved_files = []

        try:
            # Fetch runs from LangSmith
            runs = self.langsmith_client.list_runs(
                project_name=project_name,
                limit=limit
            )

            for run in runs:
                # Extract relevant data from run
                trace_data = {
                    'timestamp': run.start_time.isoformat() if run.start_time else None,
                    'run_id': str(run.id),
                    'run_type': run.run_type,
                    'name': run.name,
                    'inputs': run.inputs,
                    'outputs': run.outputs,
                    'error': run.error,
                    'execution_time': (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else None
                }

                # Save trace data
                filename = f"trace_{run.id}.json"
                filepath = self.data_dir / "traces" / filename

                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(trace_data, f, indent=2)

                saved_files.append(str(filepath))

            logger.info(f"Collected {len(saved_files)} traces from LangSmith")

        except Exception as e:
            logger.error(f"Error collecting LangSmith traces: {e}")

        return saved_files

    def load_quality_data(self) -> List[Dict[str, Any]]:
        """Load all collected quality data"""
        return self._load_data_from_dir(self.data_dir / "quality")

    def load_error_data(self) -> List[Dict[str, Any]]:
        """Load all collected error data"""
        return self._load_data_from_dir(self.data_dir / "errors")

    def load_architecture_data(self) -> List[Dict[str, Any]]:
        """Load all collected architecture data"""
        return self._load_data_from_dir(self.data_dir / "architecture")

    def _load_data_from_dir(self, directory: Path) -> List[Dict[str, Any]]:
        """Load all JSON files from a directory"""
        data = []

        if not directory.exists():
            return data

        for filepath in directory.glob("*.json"):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data.append(json.load(f))
            except Exception as e:
                logger.error(f"Error loading {filepath}: {e}")

        return data

    def _score_to_category(self, score: float) -> str:
        """Convert numeric score to quality category"""
        if score >= 85:
            return 'excellent'
        elif score >= 70:
            return 'good'
        elif score >= 50:
            return 'fair'
        else:
            return 'poor'

    def prepare_quality_training_data(self) -> tuple:
        """
        Prepare quality data for training

        Returns:
            Tuple of (features_list, labels_list)
        """
        data = self.load_quality_data()

        features_list = []
        labels_list = []

        for item in data:
            if 'metrics' in item and 'quality_category' in item:
                features_list.append(item['metrics'])
                labels_list.append(item['quality_category'])

        logger.info(f"Prepared {len(features_list)} quality training examples")
        return features_list, labels_list

    def prepare_error_training_data(self) -> tuple:
        """
        Prepare error data for training

        Returns:
            Tuple of (features_list, labels_list)
        """
        data = self.load_error_data()

        features_list = []
        labels_list = []

        for item in data:
            if 'error_features' in item and 'has_errors' in item:
                features_list.append(item['error_features'])
                labels_list.append(1 if item['has_errors'] else 0)

        logger.info(f"Prepared {len(features_list)} error training examples")
        return features_list, labels_list

    def prepare_architecture_training_data(self) -> tuple:
        """
        Prepare architecture data for training

        Returns:
            Tuple of (features_list, labels_list)
        """
        data = self.load_architecture_data()

        features_list = []
        labels_list = []

        for item in data:
            if 'architecture_features' in item and 'architecture_score' in item:
                features_list.append(item['architecture_features'])
                labels_list.append(item['architecture_score'])

        logger.info(f"Prepared {len(features_list)} architecture training examples")
        return features_list, labels_list

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about collected data"""
        return {
            'quality_samples': len(list((self.data_dir / "quality").glob("*.json"))),
            'error_samples': len(list((self.data_dir / "errors").glob("*.json"))),
            'architecture_samples': len(list((self.data_dir / "architecture").glob("*.json"))),
            'trace_samples': len(list((self.data_dir / "traces").glob("*.json"))),
            'total_samples': sum([
                len(list((self.data_dir / "quality").glob("*.json"))),
                len(list((self.data_dir / "errors").glob("*.json"))),
                len(list((self.data_dir / "architecture").glob("*.json")))
            ])
        }
