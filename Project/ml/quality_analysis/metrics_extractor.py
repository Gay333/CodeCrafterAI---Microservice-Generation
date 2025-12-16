"""
Code Metrics Extractor - Extract static code metrics for quality analysis

Extracts metrics including:
- Cyclomatic complexity
- Lines of code (SLOC, total lines, comment lines)
- Method/function count
- Nesting depth
- Code duplication indicators
- Halstead metrics
- Maintainability metrics
"""

import re
from typing import Dict, Any, List, Optional
from collections import Counter
import math
from utils.logger import get_logger

logger = get_logger(__name__)


class CodeMetricsExtractor:
    """Extract static code metrics from source code"""
    
    def __init__(self):
        """Initialize the metrics extractor"""
        self.language_patterns = self._initialize_language_patterns()
    
    def _initialize_language_patterns(self) -> Dict[str, Dict[str, str]]:
        """Initialize regex patterns for different languages"""
        return {
            'python': {
                'function': r'^\s*def\s+\w+\s*\(',
                'class': r'^\s*class\s+\w+',
                'comment': r'^\s*#|^\s*""".*?"""',
                'import': r'^\s*(?:from|import)\s+',
                'control_flow': r'\b(?:if|elif|else|for|while|try|except|with)\b',
                'operators': r'[+\-*/%=<>!&|^~]',
            },
            'java': {
                'function': r'^\s*(?:public|private|protected)?\s*(?:static)?\s*\w+\s+\w+\s*\(',
                'class': r'^\s*(?:public|private)?\s*class\s+\w+',
                'comment': r'^\s*//|^\s*/\*.*?\*/',
                'import': r'^\s*import\s+',
                'control_flow': r'\b(?:if|else|for|while|do|switch|case|try|catch)\b',
                'operators': r'[+\-*/%=<>!&|^~]',
            },
            'javascript': {
                'function': r'^\s*(?:function|const|let|var)\s+\w+\s*[=\(]|^\s*\w+\s*:\s*function',
                'class': r'^\s*class\s+\w+',
                'comment': r'^\s*//|^\s*/\*.*?\*/',
                'import': r'^\s*(?:import|require)\s*\(',
                'control_flow': r'\b(?:if|else|for|while|do|switch|case|try|catch)\b',
                'operators': r'[+\-*/%=<>!&|^~]',
            },
            'go': {
                'function': r'^\s*func\s+\w+\s*\(',
                'class': r'^\s*type\s+\w+\s+struct',
                'comment': r'^\s*//|^\s*/\*.*?\*/',
                'import': r'^\s*import\s+',
                'control_flow': r'\b(?:if|else|for|switch|case|select)\b',
                'operators': r'[+\-*/%=<>!&|^~]',
            }
        }
    
    def extract_all_metrics(self, code: str, language: str = 'python') -> Dict[str, float]:
        """
        Extract all code metrics
        
        Args:
            code: Source code to analyze
            language: Programming language
            
        Returns:
            Dictionary of metric names to values
        """
        try:
            metrics = {}
            
            # Basic line metrics
            metrics.update(self._extract_line_metrics(code))
            
            # Complexity metrics
            metrics.update(self._extract_complexity_metrics(code, language))
            
            # Structure metrics
            metrics.update(self._extract_structure_metrics(code, language))
            
            # Halstead metrics
            metrics.update(self._extract_halstead_metrics(code, language))
            
            # Maintainability metrics
            metrics.update(self._calculate_maintainability_metrics(metrics))
            
            logger.debug(f"Extracted {len(metrics)} metrics from code")
            return metrics
            
        except Exception as e:
            logger.error(f"Error extracting metrics: {e}")
            return self._get_default_metrics()
    
    def _extract_line_metrics(self, code: str) -> Dict[str, float]:
        """Extract line-based metrics"""
        lines = code.split('\n')
        total_lines = len(lines)
        
        # Count different types of lines
        blank_lines = sum(1 for line in lines if not line.strip())
        comment_lines = sum(1 for line in lines if line.strip().startswith(('#', '//', '/*', '*', '"""', "'''")))
        code_lines = total_lines - blank_lines - comment_lines
        
        return {
            'total_lines': float(total_lines),
            'code_lines': float(code_lines),
            'blank_lines': float(blank_lines),
            'comment_lines': float(comment_lines),
            'comment_ratio': float(comment_lines / max(total_lines, 1)),
            'code_density': float(code_lines / max(total_lines, 1))
        }
    
    def _extract_complexity_metrics(self, code: str, language: str) -> Dict[str, float]:
        """Extract complexity metrics including cyclomatic complexity"""
        patterns = self.language_patterns.get(language.lower(), self.language_patterns['python'])
        
        # Count control flow statements (proxy for cyclomatic complexity)
        control_flow_count = len(re.findall(patterns['control_flow'], code, re.MULTILINE))
        
        # Cyclomatic complexity = control flow statements + 1
        cyclomatic_complexity = control_flow_count + 1
        
        # Calculate nesting depth
        max_nesting = self._calculate_max_nesting_depth(code)
        avg_nesting = self._calculate_avg_nesting_depth(code)
        
        return {
            'cyclomatic_complexity': float(cyclomatic_complexity),
            'control_flow_statements': float(control_flow_count),
            'max_nesting_depth': float(max_nesting),
            'avg_nesting_depth': float(avg_nesting),
            'cognitive_complexity': float(cyclomatic_complexity * (1 + avg_nesting * 0.5))
        }
    
    def _extract_structure_metrics(self, code: str, language: str) -> Dict[str, float]:
        """Extract structural metrics"""
        patterns = self.language_patterns.get(language.lower(), self.language_patterns['python'])
        
        # Count functions, classes, imports
        function_count = len(re.findall(patterns['function'], code, re.MULTILINE))
        class_count = len(re.findall(patterns['class'], code, re.MULTILINE))
        import_count = len(re.findall(patterns['import'], code, re.MULTILINE))
        
        # Calculate average function length
        lines = code.split('\n')
        avg_function_length = len(lines) / max(function_count, 1)
        
        return {
            'function_count': float(function_count),
            'class_count': float(class_count),
            'import_count': float(import_count),
            'avg_function_length': float(avg_function_length),
            'functions_per_class': float(function_count / max(class_count, 1))
        }

    def _extract_halstead_metrics(self, code: str, language: str) -> Dict[str, float]:
        """Extract Halstead complexity metrics"""
        patterns = self.language_patterns.get(language.lower(), self.language_patterns['python'])

        # Count operators and operands (simplified)
        operators = re.findall(patterns['operators'], code)

        # Count unique and total operators/operands
        unique_operators = len(set(operators))
        total_operators = len(operators)

        # Simplified operand counting (identifiers)
        operands = re.findall(r'\b[a-zA-Z_]\w*\b', code)
        unique_operands = len(set(operands))
        total_operands = len(operands)

        # Halstead metrics
        n1 = unique_operators  # Number of distinct operators
        n2 = unique_operands   # Number of distinct operands
        N1 = total_operators   # Total number of operators
        N2 = total_operands    # Total number of operands

        # Vocabulary and length
        vocabulary = n1 + n2
        length = N1 + N2

        # Calculated metrics
        volume = length * math.log2(vocabulary) if vocabulary > 0 else 0
        difficulty = (n1 / 2.0) * (N2 / max(n2, 1)) if n2 > 0 else 0
        effort = volume * difficulty

        return {
            'halstead_vocabulary': float(vocabulary),
            'halstead_length': float(length),
            'halstead_volume': float(volume),
            'halstead_difficulty': float(difficulty),
            'halstead_effort': float(effort),
            'halstead_bugs': float(volume / 3000.0)  # Estimated bugs
        }

    def _calculate_max_nesting_depth(self, code: str) -> int:
        """Calculate maximum nesting depth"""
        max_depth = 0
        current_depth = 0

        for line in code.split('\n'):
            # Count opening and closing braces/indentation
            opening = line.count('{') + (len(line) - len(line.lstrip())) // 4
            closing = line.count('}')

            current_depth += opening - closing
            max_depth = max(max_depth, current_depth)

        return max(max_depth, 0)

    def _calculate_avg_nesting_depth(self, code: str) -> float:
        """Calculate average nesting depth"""
        depths = []
        current_depth = 0

        for line in code.split('\n'):
            if line.strip():
                opening = line.count('{') + (len(line) - len(line.lstrip())) // 4
                closing = line.count('}')

                current_depth += opening - closing
                depths.append(current_depth)

        return sum(depths) / len(depths) if depths else 0.0

    def _calculate_maintainability_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Calculate maintainability index and related metrics"""
        # Maintainability Index (MI) calculation
        # MI = 171 - 5.2 * ln(V) - 0.23 * G - 16.2 * ln(LOC)
        # Where V = Halstead Volume, G = Cyclomatic Complexity, LOC = Lines of Code

        volume = metrics.get('halstead_volume', 1)
        complexity = metrics.get('cyclomatic_complexity', 1)
        loc = metrics.get('code_lines', 1)

        # Avoid log of 0
        volume = max(volume, 1)
        complexity = max(complexity, 1)
        loc = max(loc, 1)

        mi = 171 - 5.2 * math.log(volume) - 0.23 * complexity - 16.2 * math.log(loc)
        mi = max(0, min(100, mi))  # Normalize to 0-100

        # Additional maintainability metrics
        complexity_per_loc = complexity / loc

        return {
            'maintainability_index': float(mi),
            'complexity_per_loc': float(complexity_per_loc),
            'technical_debt_ratio': float((100 - mi) / 100.0)
        }

    def _get_default_metrics(self) -> Dict[str, float]:
        """Return default metrics when extraction fails"""
        return {
            'total_lines': 0.0,
            'code_lines': 0.0,
            'blank_lines': 0.0,
            'comment_lines': 0.0,
            'comment_ratio': 0.0,
            'code_density': 0.0,
            'cyclomatic_complexity': 1.0,
            'control_flow_statements': 0.0,
            'max_nesting_depth': 0.0,
            'avg_nesting_depth': 0.0,
            'cognitive_complexity': 1.0,
            'function_count': 0.0,
            'class_count': 0.0,
            'import_count': 0.0,
            'avg_function_length': 0.0,
            'functions_per_class': 0.0,
            'halstead_vocabulary': 0.0,
            'halstead_length': 0.0,
            'halstead_volume': 0.0,
            'halstead_difficulty': 0.0,
            'halstead_effort': 0.0,
            'halstead_bugs': 0.0,
            'maintainability_index': 50.0,
            'complexity_per_loc': 0.0,
            'technical_debt_ratio': 0.5
        }

    def get_quality_score(self, metrics: Dict[str, float]) -> float:
        """
        Calculate overall quality score from metrics

        Args:
            metrics: Dictionary of extracted metrics

        Returns:
            Quality score (0-100)
        """
        # Weighted scoring based on key metrics
        mi = metrics.get('maintainability_index', 50)
        comment_ratio = metrics.get('comment_ratio', 0) * 100
        complexity = metrics.get('cyclomatic_complexity', 1)
        nesting = metrics.get('max_nesting_depth', 0)

        # Normalize complexity (lower is better)
        complexity_score = max(0, 100 - (complexity - 1) * 5)

        # Normalize nesting (lower is better)
        nesting_score = max(0, 100 - nesting * 10)

        # Weighted average
        score = (
            mi * 0.4 +
            comment_ratio * 0.2 +
            complexity_score * 0.25 +
            nesting_score * 0.15
        )

        return max(0.0, min(100.0, score))

