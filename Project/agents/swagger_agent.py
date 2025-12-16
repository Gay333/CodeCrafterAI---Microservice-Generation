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

# Import tools (optional - graceful degradation if not available)
try:
    from tools import get_global_registry, get_global_cache, AgentToolWrapper
    TOOLS_AVAILABLE = True
    logger.info("Tools system available for swagger agent")
except ImportError:
    TOOLS_AVAILABLE = False
    logger.warning("Tools system not available, running in legacy mode")


def swagger_agent(state: CodeCrafterState) -> CodeCrafterState:
    """
    Swagger agent to generate OpenAPI 3.0.0 documentation from controller code.

    Enhanced with tools:
    - OpenAPIValidatorTool: Extracts endpoints and validates OpenAPI structure

    Tools enhance the agent but are not required - graceful degradation if unavailable.
    """

    logger.info("Starting Swagger Documentation Agent")
    print("Running Swagger agent...")

    # Initialize tool results storage
    tool_results = {}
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
    # Initialise the Gemini model
    logger.debug("Initializing Gemini 2.0 Flash model for Swagger generation")
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.0-flash",
        google_api_key = os.getenv("GEMINI_API_KEY_3"),
        temperature=0.1
    )
    run_id = str(uuid4())
    if client:
                    try:
                        client.create_run(name ="Swagger agent microservices workflow", project="default",run_type = "chain",inputs={"state":state},id=run_id)
                        logger.info(f"LangSmith is using run id {run_id}")
                    except Exception:
                        run_id = None
                        logger.warning(f"No runs created in LangSmith")
    else:
                    run_id = None
    swagger_docs = {}

    service_outputs = state.get("service_outputs", {})
    logger.info(f"Generating Swagger documentation for {len(service_outputs)} services")

    for service_name, files in service_outputs.items():
        logger.debug(f"Processing Swagger for service: {service_name}")
        controller_code = files.get("controller_code", "")
        controller_code_escaped = controller_code.replace('"', '\\"').replace('\n', '\\n')

        # Use OpenAPIValidatorTool if available
        openapi_guidance = ""
        if TOOLS_AVAILABLE and controller_code:
            try:
                logger.info(f"Using OpenAPIValidatorTool for {service_name}")
                registry = get_global_registry()
                cache = get_global_cache()
                wrapper = AgentToolWrapper(registry, cache)

                validator_result = wrapper.execute_tools_for_agent([
                    {
                        'tool_name': 'OpenAPIValidatorTool',
                        'params': {
                            'controller_code': controller_code,
                            'language': state['language'],
                            'service_name': service_name
                        }
                    }
                ], parallel=False)

                if validator_result.get('OpenAPIValidatorTool') and validator_result['OpenAPIValidatorTool'].success:
                    validator_data = validator_result['OpenAPIValidatorTool'].data
                    endpoints = validator_data.get('endpoints', [])
                    openapi_structure = validator_data.get('openapi_structure', {})

                    openapi_guidance = f"\n\nDetected Endpoints ({len(endpoints)}):"
                    for ep in endpoints[:5]:  # Limit to first 5 for prompt size
                        openapi_guidance += f"\n- {ep['method']} {ep['path']}: {ep['description']}"

                    openapi_guidance += f"\n\nSuggested OpenAPI Structure:\n{json.dumps(openapi_structure, indent=2)}"

                    tool_results[service_name] = validator_result['OpenAPIValidatorTool']
                    logger.info(f"OpenAPI validation completed for {service_name}: {len(endpoints)} endpoints detected")

            except Exception as e:
                logger.warning(f"OpenAPIValidatorTool failed for {service_name}: {e}")

        prompt = f""" You are an expert in API documentation.
    Given this {state['language']} controller code, generate a Swagger (OpenAI) specification for its endpoints.
    {feedback_context}
    Controller Code:
    "{controller_code_escaped}"
    {openapi_guidance}

    Respond ONLY in this JSON formate:
    {{
        "filename" : "swagger.yaml",
        "content": "---\\nopenapi: 3.0.0\\ninfo:\\n title: {service_name} API\\n..."
    }}
    """
        try:
            # create a HumanMessage with the prompt
            logger.debug(f"Sending Swagger generation request to LLM for {service_name}")
            message = HumanMessage(content=prompt)

            # Generate the response
            response = model.invoke([message])
            logger.debug(f"Received response from LLM for {service_name}")

            # Extract the text from the response
            raw_text = response.content.strip()

            # clean the response
            raw_text = raw_text.strip("'''json").strip("'''").strip()
            if raw_text.startswith("'''"):
                raw_text = raw_text.split("'''")[1].strip()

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
                logger.info(f"Swagger documentation generated successfully for {service_name}")
            except json.JSONDecodeError:
                logger.warning(f"JSON parsing failed for {service_name}, using minimal structure")
                # If JSON Parsing fails, create a minimal valid structure
                parsed = {
                    "filename": f"{service_name}_swagger.yaml",
                    "content": f"openapi: 3.0.0\ninfo:\n title: {service_name} API\npaths: {{}}"
                }

            swagger_docs[service_name] = parsed

        except Exception as e:
            error_msg = f"[Swagger Error for {service_name}] {e}"
            logger.error(f"Swagger generation failed for {service_name}: {str(e)}", exc_info=True)
            swagger_docs[service_name] = {
            "filename": f"{service_name}_swagger.yaml",
            "content": f"openapi: 3.0.0\ninfo:\n title: {service_name} API\npaths: {{}}"
            }
            continue

    logger.info(f"Swagger Agent completed successfully for {len(swagger_docs)} services")
    updated_state = {
        "swagger_outputs": swagger_docs,
        "swagger_complete": True,
        "swagger_error": ""
    }

    # Add tool results as metadata (non-breaking)
    if tool_results:
        updated_state["_tool_results"] = {
            name: result.data for name, result in tool_results.items() if result.success
        }
        updated_state["_tool_metadata"] = {
            "executed_tools": list(tool_results.keys()),
            "successful_tools": [name for name, result in tool_results.items() if result.success],
            "total_execution_time": sum(r.execution_time for r in tool_results.values())
        }

    print("Swagger agent completed successfully")
    #print(updated_state)
    if run_id and client:
        try:
            client.update_run(run_id=run_id,outputs={"status":"completed",
                    "state":updated_state
            })
            logger.info("LangSmith has updated run.")
        except Exception as e:
            logger.info(f"Langsmith run finalize failed: {e}")

    return {**state, **updated_state}


            
        
      

        
        
