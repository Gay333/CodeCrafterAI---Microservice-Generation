import os
import json
from typing import Dict, Any
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import CodeCrafterState, get_file_extension
from utils.logger import get_logger
import base64
import re
from uuid import uuid4
from langsmith import traceable, Client
from langsmith.run_helpers import trace
import requests
load_dotenv()
logger = get_logger(__name__)
from utils.sqllite_helper import get_last_feedback

try:
    from tools import get_global_registry, get_global_cache, AgentToolWrapper
    TOOLS_AVAILABLE = True
    logger.info("Tools system available for planning agent")
except ImportError:
    TOOLS_AVAILABLE = False
    logger.warning("Tools system not available, running in legacy mode")


try:
        client = Client()
        logger.info("Langsmith tracer initialized")
except Exception as e:
        Client = None
        traceable = None
        logger.warning("Langsmith import success but initialization failed: ",{e})


def planning_agent(state: CodeCrafterState) -> CodeCrafterState:
    """
    Planning agent to analyze user stories and extract features, services, and architecture recommendations.

    Enhanced with tools:
    - DomainAnalysisTool: Detects domain patterns and provides architecture suggestions
    - ArchitecturePatternTool: Recommends microservices vs monolith
    - ServiceNamingTool: Ensures consistent naming conventions

    Tools enhance the agent but are not required - graceful degradation if unavailable.
    """
    run_id = str(uuid4())
    if client:
                    try:
                        client.create_run(name ="Planning agent microservices workflow", project="default",run_type = "chain",inputs={"state":state},id=run_id)
                        logger.info(f"LangSmith is using run id {run_id}")
                    except Exception:
                        run_id = None
                        logger.warning(f"No runs created in LangSmith")
    else:
                    run_id = None
    logger.info("Starting Planning Agent")
    logger.debug(f"User story length: {len(state['user_story'])} characters, Language: {state['language']}")
    print("Running planning agent...")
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
    tool_results = {}
    if TOOLS_AVAILABLE:
        try:
            logger.info("Executing planning tools for enhanced analysis")
            registry = get_global_registry()
            cache = get_global_cache()
            wrapper = AgentToolWrapper(registry, cache)

            # Execute tools in parallel
            tool_configs = [
                {
                    'tool_name': 'DomainAnalysisTool',
                    'params': {'user_story': state['user_story']}
                },
                {
                    'tool_name': 'ArchitecturePatternTool',
                    'params': {
                        'features': state.get('features', []),
                        'services': state.get('services', []),
                        'user_story': state['user_story']
                    }
                }
            ]

            tool_results = wrapper.execute_tools_for_agent(tool_configs, parallel=True)
            logger.info(f"Tools executed: {len(tool_results)} results")

        except Exception as e:
            logger.warning(f"Tool execution failed, continuing without tools: {e}")
            tool_results = {}

    # Initialise the Gemini model
    logger.debug("Initializing Gemini 2.0 Flash model for planning")
    model = ChatGoogleGenerativeAI(
        model = "gemini-2.0-flash",
        google_api_key = os.getenv("GEMINI_API_KEY_1"),
        temperature=0.1
    )

    user_story_escaped = state["user_story"].replace('"', '\\"').replace('\n', '\\n')

    # Enhance prompt with tool results if available
    tool_context = ""
    if tool_results:
        domain_result = tool_results.get('DomainAnalysisTool')
        arch_result = tool_results.get('ArchitecturePatternTool')

        if domain_result and domain_result.success:
            domain_data = domain_result.data
            tool_context += f"\n\nDomain Analysis (detected: {domain_data.get('detected_domain', 'generic')}):"
            tool_context += f"\n- Recommended architecture hints: {json.dumps(domain_data.get('architecture_hints', {}), indent=2)}"

        if arch_result and arch_result.success:
            arch_data = arch_result.data
            tool_context += f"\n\nArchitecture Recommendation: {arch_data.get('recommendation', 'microservices')}"
            tool_context += f"\n- Reasoning: {arch_data.get('reasoning', '')}"

    
    prompt = f"""You are a software architect. Read the following user story and perform two tasks:

    1. Extract the following:
      - A list of core features (verbs like "register", "login", "subscribe")
      - Corresponding service names based on standard microservice naming conventions
      - OPtional architectural hints mentioned by the user (e.g., architecture style, DB, messaging, cache)
    
    2. Based on the features, services, and backend language, recommend the most suitable microservice architecture and infrastructure stack. Priortize any user-specified preferences when provided.

    3. Ensure that for every feature, there is a service present. For every feature, there should be a unique service present. NUMBER OF FEATURES MUST EQUAL NUMBER OF SERVICES.

    User Story:
    "{user_story_escaped}"

    Backend_language: {state["language"]}
    {tool_context}

    {feedback_context}

    Respond ONLY in this JSON format:
    {{
        "features": [...],
        "services": [...],
        "architecture_hints": {{
            "architecture": "REST | gRPC | Event-driven | None",
            "database": "PostgreSQL | MongoDB | DynamoDB | None",
            "messaging": "Kafka | SQS | None",
            "cache": "Redis | None",
            "api_gateway": "Spring Cloud Gateway | Express Gateway | Ocelot | None",
            "service_discovery": "Eureka | Consul | None" 
        }},
        "architecture_config": {{
            "architecture": "...",
            "database": "...",
            "messaging": "...",
            "cache": "...",
            "api_gateway": "...",
            "service_discovery": "..."
        }}
        No markdown. No commentary. No explanations. ONLY return the valid json file.
    }}"""
    try:
        # create a HumanMessage with the prompt
        logger.debug("Sending planning request to LLM")
        message = HumanMessage(content=prompt)

        # Generate the response
        response = model.invoke([message])
        logger.debug("Received response from LLM")

        # Extract  the text from the response
        raw_text = response.content.strip()

        if not raw_text:
            logger.error("Planning agent received empty response from LLM")
            raise ValueError("Planning agent recieved empty response!")

        match = re.search(r'```json(.*?)```',raw_text,re.DOTALL)
    
        if match:
            raw_text=match.group(1).strip()
        else:
            raw_text = raw_text.strip()

        logger.debug("Parsing JSON response from LLM")
        # Parse JSON
        json_output = json.loads(raw_text)

        # update state with the results
        features = json_output.get("features", [])
        services = json_output.get("services", [])

        logger.info(f"Planning completed: {len(features)} features, {len(services)} services extracted")
        logger.debug(f"Features: {features}")
        logger.debug(f"Services: {services}")

        # Post-process with ServiceNamingTool if available
        if TOOLS_AVAILABLE and services:
            try:
                logger.info("Normalizing service names with ServiceNamingTool")
                registry = get_global_registry()
                cache = get_global_cache()
                wrapper = AgentToolWrapper(registry, cache)

                naming_result = wrapper.execute_tools_for_agent([
                    {
                        'tool_name': 'ServiceNamingTool',
                        'params': {
                            'services': services,
                            'language': state['language']
                        }
                    }
                ], parallel=False)

                if naming_result.get('ServiceNamingTool') and naming_result['ServiceNamingTool'].success:
                    normalized_data = naming_result['ServiceNamingTool'].data
                    services = normalized_data.get('normalized_services', services)
                    logger.info(f"Service names normalized: {services}")
                    tool_results.update(naming_result)

            except Exception as e:
                logger.warning(f"Service naming normalization failed: {e}")


        updated_state = {
            "features": features,
            "services": services,
            "architecture_hints": json_output.get("architecture_hints", {}),
            "architecture_config": json_output.get("architecture_config", {}),
            "planning_complete": True,
            "planning_error": ""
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

        logger.info("Planning Agent completed successfully")
        if run_id and client:
            try:
                client.update_run(run_id=run_id,outputs={"status":"completed",
                        "state":updated_state
                })
                logger.info("LangSmith has updated run.")
            except Exception as e:
                logger.info(f"Langsmith run finalize failed: {e}")

        return {**state, **updated_state}

    except Exception as e:
        error_msg = f"[PlanningAgent Error] {e}"
        logger.error(f"Planning Agent failed: {error_msg}", exc_info=True)
        #print(error_msg)
        return {**state, "planning_error": error_msg, "planning_complete":False, "error_occurred": True}
