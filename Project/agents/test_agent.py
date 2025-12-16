import os
import json
import re
from typing import Dict, Any
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import CodeCrafterState, get_file_extension
from utils.logger import get_logger
from langsmith import traceable, Client
from langsmith.run_helpers import trace
from uuid import uuid4
from utils.sqllite_helper import get_last_feedback

load_dotenv()

# Initialize logger
logger = get_logger(__name__)
try:
        client = Client()
        logger.info("Langsmith tracer initialized")
except Exception as e:
        Client = None
        traceable = None
        logger.warning("Langsmith import success but initialization failed: ",{e})


def generate_tests(state: CodeCrafterState) -> CodeCrafterState:
    """TODO: Implement test agent to generate unit test code for controller and service code."""

    logger.info("Starting Test Generation Agent")
    print("Running the test agent...")

    logger.debug("Initializing Gemini 2.0 Flash model for test generation")
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.0-flash",
        google_api_key = os.getenv("GEMINI_API_KEY_4"),
        temperature=0.1
    )
    run_id = str(uuid4())

    if client:
                    try:
                        client.create_run(name ="Test agent microservices workflow", project="default",run_type = "chain",inputs={"state":state},id=run_id)
                        logger.info(f"LangSmith is using run id {run_id}")
                    except Exception:
                        run_id = None
                        logger.warning(f"No runs created in LangSmith")
    else:
                    run_id = None

    test_files = {}
    past_feedbacks = get_last_feedback()
    feedback_context = ""
    if past_feedbacks:
        last_feedback = past_feedbacks[0]  # Most recent
        feedback_context += "\n\n### Past Feedback & Agent Results\n"
        
        if last_feedback.get("planning_feedback"):
            feedback_context += f"- Planning feedback: {json.dumps(last_feedback['planning_feedback'], indent=2)}\n"
        if last_feedback.get("codegen_feedback"):
            feedback_context += f"- Code generation feedback: {json.dumps(last_feedback['codegen_feedback'], indent=2)}\n"
        if last_feedback.get("swagger_feedback"):
            feedback_context += f"- Documentation feedback: {json.dumps(last_feedback['swagger_feedback'], indent=2)}\n"
        if last_feedback.get("tests_feedback"):
            feedback_context += f"- Test feedback: {json.dumps(last_feedback['tests_feedback'], indent=2)}\n"

        # Optionally include past agent outputs
        feedback_context += "\n### Previous Agent Outputs\n"
        feedback_context += f"- Planning output: {json.dumps(last_feedback.get('planning_output', {}), indent=2)}\n"
        feedback_context += f"- Codegen output: {json.dumps(last_feedback.get('codegen_output', {}), indent=2)}\n"
        feedback_context += f"- Swagger output: {json.dumps(last_feedback.get('swagger_output', {}), indent=2)}\n"
        feedback_context += f"- Tests output: {json.dumps(last_feedback.get('tests_output', {}), indent=2)}\n"
        # Execute tools if available (pre-processing)

    service_outputs = state.get("service_outputs", {})
    logger.info(f"Generating tests for {len(service_outputs)} services")

    for service_name, files in service_outputs.items():
        logger.debug(f"Processing tests for service: {service_name}")
        # Fix: Use correct keys from codegen agent output
        controller_code = files.get("controller", "")
        service_code = files.get("service", "")

        # Skip if no code to test
        if not controller_code and not service_code:
            logger.warning(f"No controller or service code found for {service_name}, skipping test generation")
            continue

        prompt = f"""You are a senior {state['language']} test automation engineer.
        Feedback Context: {feedback_context}
Write comprehensive unit test code for the following controller and service.

Controller Code:
{controller_code}

Service Code:
{service_code}

Generate complete, runnable unit tests that cover:
- All controller endpoints
- All service methods
- Edge cases and error handling
- Mock external dependencies

Respond ONLY in this JSON format (no markdown, no extra text):
{{
    "filename": "{service_name}Test.{get_file_extension(state['language'])}",
    "content": "... complete test code here ..."
}}
"""

        try:
            logger.debug(f"Sending test generation request to LLM for {service_name}")
            message = HumanMessage(content=prompt)
            response = model.invoke([message])
            logger.debug(f"Received response from LLM for {service_name}")

            # Extract and clean the response
            raw_text = response.content.strip()

            # Clean the response - remove markdown code blocks
            raw_text = raw_text.strip("```json").strip("```").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1].strip()

            # Try to find JSON in the response
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if json_match:
                raw_text = json_match.group(0)

            # Clean up control characters
            raw_text = raw_text.replace("\\r", "").replace("\\t", "  ").replace("\\x00", "")
            raw_text = re.sub(r"[\x01-\x08\x0B-\x0C\x0E-\x1F\x7F]", "", raw_text)

            # Parse JSON with better error handling
            try:
                parsed = json.loads(raw_text)
                logger.info(f"Tests generated successfully for service: {service_name}")
            except json.JSONDecodeError as json_err:
                logger.warning(f"JSON parsing failed for {service_name}: {json_err}, using minimal structure")
                # If JSON parsing fails, create a minimal valid structure
                parsed = {
                    "filename": f"{service_name}Test.{get_file_extension(state['language'])}",
                    "content": f"// Test generation failed for {service_name}\n// Please write tests manually"
                }

            test_files[service_name] = parsed

        except Exception as e:
            error_msg = f"[TestAgent Error for {service_name}] {e}"
            logger.error(f"Test generation failed for {service_name}: {str(e)}", exc_info=True)
            # Provide fallback test structure
            test_files[service_name] = {
                "filename": f"{service_name}Test.{get_file_extension(state['language'])}",
                "content": f"// Test generation failed for {service_name}\n// Error: {str(e)}\n// Please write tests manually"
            }
            continue

    logger.info(f"Test Agent completed successfully for {len(test_files)} services")
    updated_state = {
        "test_outputs": test_files,
        "tests_complete": True,
        "test_error": ""
    }

    print("Test agent completed successfully")
    if run_id and client:
        try:
            client.update_run(run_id=run_id,outputs={"status":"completed",
                    "state":updated_state
            })
            logger.info("LangSmith has updated run.")
        except Exception as e:
            logger.info(f"Langsmith run finalize failed: {e}")

    return {**state, **updated_state}

