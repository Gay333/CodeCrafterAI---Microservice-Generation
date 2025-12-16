import os
import json
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import CodeCrafterState, get_file_extension
from utils.logger import get_logger
from langsmith import traceable, Client
from langsmith.run_helpers import trace
import re
from uuid import uuid4

# Import ML error prediction components
try:
    from ml.quality_analysis import ErrorPredictor
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    get_logger(__name__).warning("ML error prediction not available. Using LLM-only mode.")

logger = get_logger(__name__)


def error(parsed, language: str = 'python'):
    """
    Enhanced error detection agent with ML-based error prediction

    Args:
        parsed: Dictionary with 'controller', 'service', 'model' code
        language: Programming language

    Returns:
        LLM error detection response enhanced with ML predictions
    """
    # Step 1: Run ML-based error prediction
    ml_predictions = {}
    if ML_AVAILABLE:
        try:
            ml_predictions = _run_ml_error_prediction(parsed, language)
            logger.info(f"ML error prediction completed. High-risk areas: {len(ml_predictions.get('all_risk_areas', []))}")
        except Exception as e:
            logger.warning(f"ML error prediction failed: {e}. Falling back to LLM-only mode.")
            ml_predictions = {}

    # Step 2: Generate enhanced prompt with ML predictions
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.0-flash",
        google_api_key = os.getenv("GEMINI_API_KEY_6"),
        temperature=0.1
    )

    # Build enhanced prompt
    if ml_predictions:
        error_prompt = _build_enhanced_error_prompt(parsed, ml_predictions)
    else:
        # Fallback to original prompt
        error_prompt = f'''
                You are an error - detection agent. Identify and FIX all syntax, logical, and runtime errors. Respond ONLY in JSON:
                {{
                    "controller_feedback":"<errors>",
                    "service_feedback":"<errors>",
                    "model_feedback":"<errors>"

                }}

                DO NOT describe. No markdowns. No commentary. Give ONLY DIRECT rewritten improved code.
                '''

    llm_response = model.invoke([HumanMessage(content=error_prompt)]).content
    return llm_response


def _run_ml_error_prediction(parsed: Dict[str, str], language: str) -> Dict[str, Any]:
    """
    Run ML-based error prediction on code

    Args:
        parsed: Dictionary with code components
        language: Programming language

    Returns:
        Dictionary with ML prediction results
    """
    error_predictor = ErrorPredictor()

    results = {
        'controller': None,
        'service': None,
        'model': None,
        'all_risk_areas': [],
        'high_risk_components': [],
        'error_summary': {}
    }

    # Analyze each component
    components = ['controller', 'service', 'model']

    for component in components:
        if component in parsed and parsed[component]:
            try:
                analysis = error_predictor.analyze_code(parsed[component], language)
                results[component] = analysis

                # Collect risk areas
                risk_areas = analysis.get('risk_areas', [])
                if risk_areas:
                    for area in risk_areas:
                        area['component'] = component
                        results['all_risk_areas'].append(area)

                # Track high-risk components
                error_prob = analysis.get('error_prediction', {}).get('error_probability', 0)
                if error_prob > 0.5:
                    results['high_risk_components'].append({
                        'component': component,
                        'probability': error_prob,
                        'risk_level': analysis.get('error_prediction', {}).get('risk_level', 'unknown')
                    })

            except Exception as e:
                logger.error(f"Error predicting errors in {component}: {e}")

    # Generate error summary
    results['error_summary'] = _generate_error_summary(results['all_risk_areas'])

    return results


def _generate_error_summary(risk_areas: List[Dict[str, Any]]) -> Dict[str, int]:
    """Generate summary of error types"""
    summary = {
        'syntax': 0,
        'logic': 0,
        'runtime': 0,
        'type': 0,
        'total': len(risk_areas)
    }

    for area in risk_areas:
        error_type = area.get('type', 'unknown')
        if error_type in summary:
            summary[error_type] += 1

    return summary


def _build_enhanced_error_prompt(parsed: Dict[str, str], ml_predictions: Dict[str, Any]) -> str:
    """
    Build enhanced prompt with ML error predictions

    Args:
        parsed: Dictionary with code components
        ml_predictions: ML prediction results

    Returns:
        Enhanced prompt string
    """
    risk_areas = ml_predictions.get('all_risk_areas', [])
    high_risk = ml_predictions.get('high_risk_components', [])
    error_summary = ml_predictions.get('error_summary', {})

    # Build risk areas text
    risk_text = ""
    if risk_areas:
        risk_text = "\n".join([
            f"- [{area.get('component', 'unknown').upper()}] {area.get('severity', 'unknown').upper()}: {area.get('message', 'Unknown issue')}"
            for area in risk_areas[:10]  # Top 10 risk areas
        ])
    else:
        risk_text = "No high-risk areas detected"

    # Build high-risk components text
    high_risk_text = ""
    if high_risk:
        high_risk_text = "\n".join([
            f"- {comp['component'].upper()}: {comp['risk_level'].upper()} risk (probability: {comp['probability']:.2f})"
            for comp in high_risk
        ])
    else:
        high_risk_text = "All components have low error probability"

    prompt = f'''
You are an error-detection agent enhanced with ML-based error prediction.

ERROR PREDICTION ANALYSIS:
Total Potential Issues: {error_summary.get('total', 0)}
- Syntax Issues: {error_summary.get('syntax', 0)}
- Logic Issues: {error_summary.get('logic', 0)}
- Runtime Issues: {error_summary.get('runtime', 0)}
- Type Issues: {error_summary.get('type', 0)}

HIGH-RISK COMPONENTS:
{high_risk_text}

IDENTIFIED RISK AREAS:
{risk_text}

TASK:
Identify and FIX all syntax, logical, and runtime errors, with special focus on the high-risk areas identified above.
Respond ONLY in JSON:
{{
    "controller_feedback":"<errors>",
    "service_feedback":"<errors>",
    "model_feedback":"<errors>"
}}

IMPORTANT:
- Prioritize fixing issues in high-risk components
- Address all identified risk areas
- DO NOT describe. No markdowns. No commentary. Give ONLY DIRECT rewritten improved code.
'''

    return prompt
