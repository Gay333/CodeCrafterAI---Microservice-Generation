import os
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import CodeCrafterState, get_file_extension
from utils.logger import get_logger
from langsmith import traceable, Client
from langsmith.run_helpers import trace
from uuid import uuid4
import re

# Import ML quality analysis components
try:
    from ml.quality_analysis import CodeMetricsExtractor, QualityClassifier
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    get_logger(__name__).warning("ML quality analysis not available. Using LLM-only mode.")

logger = get_logger(__name__)


def feedback(parsed, language: str = 'python'):
    """
    Enhanced feedback agent with ML-based quality analysis

    Args:
        parsed: Dictionary with 'controller', 'service', 'model' code
        language: Programming language

    Returns:
        LLM feedback response enhanced with ML insights
    """
    # Step 1: Extract code metrics and run ML quality analysis
    ml_insights = {}
    if ML_AVAILABLE:
        try:
            ml_insights = _run_ml_quality_analysis(parsed, language)
            logger.info(f"ML quality analysis completed. Overall score: {ml_insights.get('overall_score', 'N/A')}")
        except Exception as e:
            logger.warning(f"ML quality analysis failed: {e}. Falling back to LLM-only mode.")
            ml_insights = {}

    # Step 2: Generate enhanced prompt with ML insights
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.0-flash",
        google_api_key = os.getenv("GEMINI_API_KEY_5"),
        temperature=0.1
    )

    # Build enhanced prompt
    if ml_insights:
        feedback_prompt = _build_enhanced_prompt(parsed, ml_insights)
    else:
        # Fallback to original prompt
        feedback_prompt = f'''
                You are a code review agent. Provide HIGH_QUALITY improvement for the following code.
                Respond ONLY in JSON with this structure:
                {{
                    "controller_feedback":"<improvements>",
                    "service_feedback":"<improvements>",
                    "model_feedback":"<improvements>"

                }}

                DO NOT describe. No markdowns. No commentary. Give ONLY DIRECT rewritten improved code.
                '''

    llm_response = model.invoke([HumanMessage(content=feedback_prompt)]).content
    return llm_response


def _run_ml_quality_analysis(parsed: Dict[str, str], language: str) -> Dict[str, Any]:
    """
    Run ML-based quality analysis on code

    Args:
        parsed: Dictionary with code components
        language: Programming language

    Returns:
        Dictionary with ML analysis results
    """
    quality_classifier = QualityClassifier()

    results = {
        'controller': None,
        'service': None,
        'model': None,
        'overall_score': 0.0,
        'key_issues': [],
        'suggestions': []
    }

    # Analyze each component
    components = ['controller', 'service', 'model']
    scores = []

    for component in components:
        if component in parsed and parsed[component]:
            try:
                analysis = quality_classifier.analyze_code(parsed[component], language)
                results[component] = analysis
                scores.append(analysis['quality_score'])

                # Collect suggestions
                if analysis.get('suggestions'):
                    for suggestion in analysis['suggestions'][:3]:  # Top 3 suggestions
                        results['suggestions'].append(f"{component.capitalize()}: {suggestion}")

                # Identify key issues
                if analysis['quality_score'] < 70:
                    results['key_issues'].append(
                        f"{component.capitalize()} has quality score {analysis['quality_score']:.1f}"
                    )

            except Exception as e:
                logger.error(f"Error analyzing {component}: {e}")

    # Calculate overall score
    if scores:
        results['overall_score'] = sum(scores) / len(scores)

    return results


def _build_enhanced_prompt(parsed: Dict[str, str], ml_insights: Dict[str, Any]) -> str:
    """
    Build enhanced prompt with ML insights

    Args:
        parsed: Dictionary with code components
        ml_insights: ML analysis results

    Returns:
        Enhanced prompt string
    """
    overall_score = ml_insights.get('overall_score', 0)
    suggestions = ml_insights.get('suggestions', [])
    key_issues = ml_insights.get('key_issues', [])

    # Build suggestions text
    suggestions_text = "\n".join(f"- {s}" for s in suggestions[:5]) if suggestions else "No major issues detected"
    issues_text = "\n".join(f"- {i}" for i in key_issues) if key_issues else "Code quality is acceptable"

    prompt = f'''
You are a code review agent enhanced with ML-based quality analysis.

CODE QUALITY ANALYSIS:
- Overall Quality Score: {overall_score:.1f}/100
- Quality Level: {"Excellent" if overall_score >= 85 else "Good" if overall_score >= 70 else "Fair" if overall_score >= 50 else "Needs Improvement"}

KEY ISSUES IDENTIFIED:
{issues_text}

ML-GENERATED IMPROVEMENT SUGGESTIONS:
{suggestions_text}

TASK:
Provide HIGH_QUALITY improvements for the following code, focusing on the issues and suggestions above.
Respond ONLY in JSON with this structure:
{{
    "controller_feedback":"<improvements>",
    "service_feedback":"<improvements>",
    "model_feedback":"<improvements>"
}}

IMPORTANT:
- Focus on the specific issues identified above
- Prioritize improvements that will have the most impact on code quality
- DO NOT describe. No markdowns. No commentary. Give ONLY DIRECT rewritten improved code.
'''

    return prompt

