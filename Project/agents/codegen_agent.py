import os
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import CodeCrafterState, get_file_extension
from utils.logger import get_logger
from agents.feedback_agent import feedback
from agents.error_identifier_agent import error
from utils.sqllite_helper import get_last_feedback
import re
import json5
from uuid import uuid4

try:
    from langsmith import Client
    from langsmith.run_helpers import traceable
    langsmith_avaliable = True
    client = Client()
except Exception:
    Client = None
    traceable = None
    langsmith_avaliable = False
load_dotenv()

# Initialize logger
logger = get_logger(__name__)


try:
    from tools import get_global_registry, get_global_cache, AgentToolWrapper
    TOOLS_AVAILABLE = True
    logger.info("Tools system available for codegen agent")
except ImportError:
    TOOLS_AVAILABLE = False
    logger.warning("Tools system not available, running in legacy mode")




def extract_json(text:str)->Optional[Dict[str,Any]]:
    '''
    Extract the top-level balanced JSON object found inside the LLM response
    '''
    if not text or not isinstance(text,str):
        return None
    try:
        cleaned = re.sub(r"```(?:json)?","",text,flags=re.IGNORECASE).strip().replace("```","")
        brace_count = 0
        start_idx = None
        in_string = False

        for i, ch in enumerate(cleaned):
            if ch=='"' and (i==0 or cleaned[i-1]!="\\"):
                in_string = not in_string
            if in_string:
                continue
            if ch =="{":
                if start_idx is None:
                    start_idx = i
                brace_count+=1
            elif ch=="}":
                brace_count-=1
                if brace_count==0 and start_idx is not None:
                    json_text = cleaned[start_idx:i+1]
                    try:
                        return json5.loads(json_text)
                    except json.JSONDecodeError:
                        fixed = re.sub(r",\s*(?=[}\]])", "", json_text)
                        try:
                            return json5.loads(fixed)
                        except Exception as e:
                            print(f"JSON Decode error after fix: {e}")
                            return None
    except Exception as e:
        print(f"Error occured: {e}")
        return None

def minimal_stub(feature:str,service:str)->Dict[str,Any]:
    '''
    Fallback JSON structure in case the LLM fails or provides invalid output
    '''

    return{
        "controller":f"//Failed to generate. Stub for {feature} - {service} controller",
        "service":f"//Failed to generate. Stub for {feature} - {service} service",
        "model":f"//Failed to generate. Stub for {feature} - {service} model",
        "language":"python"
    }


    
def extract_json_new(llm_text:str)->Dict[str,Any]:
    '''
    Extracts controller/service/model from fenced blocks.
    '''
    def get_block(name):
        pattern=rf'```{name}\s*(.*?)```'
        match = re.search(pattern,llm_text,re.DOTALL)
        return match.group(1).strip() if match else None
    metadata = get_block("metadata") or ""
    language = (metadata.split(":",1)[1].strip() if ":" in metadata else "").strip()
    language = language if language else "python"
    return {
        "controller":get_block("controller"),
        "service":get_block("service"),
        "model":get_block("model"),
        "language":language
    }

def codegen_agent(state: CodeCrafterState) -> CodeCrafterState:
    """
    Code generation agent to generate controller, service, and model code for each feature-service pair.

    Enhanced with tools:
    - CodePatternTool: Provides language-specific patterns and best practices
    - DatabaseSchemaTool: Suggests database schemas and relationships

    Code generation agent:
    1. Generates the initial code for each service feature pair.
    2. Sends generated code in parallel to:
        - Feedback agent (for improvements)
        - Error Agent (syntax/logical/runtime issues)
    3. Incorporates their responses and iterates up to 3 times.
    4. Returns final improved code
    """
    logger.info("Starting Code Generation Agent")
    print("Running Codegen Agent...")
    run_id = str(uuid4())
    if client:
                    try:
                        client.create_run(name ="Code Gen agent microservices workflow", project="default",run_type = "chain",inputs={"state":state},id=run_id)
                        logger.info(f"LangSmith is using run id {run_id}")
                    except Exception:
                        run_id = None
                        logger.warning(f"No runs created in LangSmith")
    else:
                    run_id = None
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
            logger.info("Executing code generation tools for enhanced patterns")
            registry = get_global_registry()
            cache = get_global_cache()
            wrapper = AgentToolWrapper(registry, cache)

            # Execute tools in parallel
            tool_configs = [
                {
                    'tool_name': 'CodePatternTool',
                    'params': {'language': state['language']}
                },
                {
                    'tool_name': 'DatabaseSchemaTool',
                    'params': {
                        'features': state.get('features', []),
                        'services': state.get('services', []),
                        'architecture_config': state.get('architecture_config', {})
                    }
                }
            ]

            tool_results = wrapper.execute_tools_for_agent(tool_configs, parallel=True)
            logger.info(f"Tools executed: {len(tool_results)} results")

        except Exception as e:
            logger.warning(f"Tool execution failed, continuing without tools: {e}")
            tool_results = {}

    try:
        logger.debug("Initializing Gemini 2.0 Flash model for code generation")
        model = ChatGoogleGenerativeAI(
            model = "gemini-2.0-flash",
            api_key = os.getenv("GEMINI_API_KEY_2"),
            temperature = 0.1
        )

        features = state.get("features") or []
        services = state.get("services") or []
        arch_cfg = state.get("architecture_config") or {}
        language = state.get("language") or ""
        
        logger.info(f"Generating code for {len(features)} features and {len(services)} services in {language}")
        logger.debug(f"Architecture config: {arch_cfg}")

        #print("HERE2")
        service_files: Dict[str,Any] = {}
        if len(features)!=len(services) and len(features)!=0:
            logger.error(f"Feature-Service mismatch: {len(features)} features vs {len(services)} services")
            raise ValueError("Features and Services must be at same length!")
        #print("HERE3")
        MAX_ITERS = 2

        for feature,service in zip(features,services):
            logger.debug(f"Generating code for feature: {feature}, service: {service}")

            # Build tool context for this service
            tool_context = ""
            if tool_results:
                pattern_result = tool_results.get('CodePatternTool')
                schema_result = tool_results.get('DatabaseSchemaTool')

                if pattern_result and pattern_result.success:
                    pattern_data = pattern_result.data
                    tool_context += f"\n\nRecommended Framework: {pattern_data.get('framework', 'N/A')}"
                    tool_context += f"\nBest Practices: {json.dumps(pattern_data.get('best_practices', []), indent=2)}"
                    tool_context += f"\nCode Patterns: {json.dumps(pattern_data.get('patterns', {}), indent=2)}"

                if schema_result and schema_result.success:
                    schema_data = schema_result.data
                    service_lower = service.lower().replace('service', '').strip()
                    schemas = schema_data.get('schemas', {})
                    if service_lower in schemas:
                        tool_context += f"\n\nDatabase Schema for {service}:"
                        tool_context += f"\n{json.dumps(schemas[service_lower], indent=2)}"

            base_prompt = f"""You are a code generation agent that produces {language} code. Produce clean, production-ready code. Generate the following for the pair Feature {feature} and Service {service}:
            Architecture configuration: {json.dumps(arch_cfg,default=str,indent=2)}
            {tool_context}
            {feedback_context}
            The output must return FOUR SEPERATE FENCED CODE blocks:
            1. A controller block:
            ```controller
            <controller code here>
            2. A service code block:
            ```service
            <service code here>
            3. A model code block:
            ```model
            <model code here>
            2. A metadata block with only the language:
            ```metadata
            language : <{language}>
            No explanations, markdowns or comments. Produce {language} code ONLY. Return only the four seperate fenced code blocks and nothing else.
            """
            
            #First iteration

            logger.debug(f"Sending code generation request to LLM for {service}")
            llm_response = model.invoke([HumanMessage(content=base_prompt)]).content

            logger.debug(f"Received response from LLM for {service}")
            parsed = extract_json_new(llm_response)

            if parsed is None:
                logger.warning(f"Failed to parse JSON for {service}, using minimal stub")
                parsed = minimal_stub(feature, service)
            if 'language' not in parsed or not parsed['language']:
                parsed['language'] = "python"
            parsed['extension'] = get_file_extension(parsed['language'])
            
            #Iteration for feedback and errors
            for iteration in range(MAX_ITERS):
                logger.info(f"[{service}] Iteration {iteration+1} - Sending to feedback + error agents")
                controller_code = parsed['controller']
                service_code = parsed['service']
                model_code = parsed['model']

                #Feedback with ML-enhanced analysis
                feedback_response = feedback(parsed, language=language)
                feedback_json = extract_json(feedback_response)

                #Error identifier with ML-enhanced prediction
                error_response = error(parsed, language=language)
                error_json = extract_json(error_response)

                #Pass feedback and error response
                final_prompt = f"""You are a code generation agent that produces {language} code based on suggestions for improvement. Produce clean, production-ready code based on the improvements provided. 
                The impovement suggestions are as follows:
                {{
                    "original code": {parsed}
                    "feedback for improvement of code": {feedback_json},
                    "Errors present in the code": {error_json}
                }}
                USE THE SUGGESTIONS TO IMPROVE THE CODE.Generate the following for the pair Feature {feature} and Service {service}: Architecture configuration: {json.dumps(arch_cfg,default=str,indent=2)}
                The output must return FOUR SEPERATE FENCED CODE blocks:
            1. A controller block:
            ```controller
            <controller code here>
            2. A service code block:
            ```service
            <service code here>
            3. A model code block:
            ```model
            <model code here>
            2. A metadata block with only the language:
            language : <language of the code>
            No explanations, markdowns or comments. Produce {language} code ONLY. Return only the four seperate fenced code blocks and nothing else.
            """
            logger.debug(f"Sending code generation request to LLM for {service}")
            llm_response_final = model.invoke([HumanMessage(content=final_prompt)]).content
            

            logger.debug(f"Received response from LLM for {service}")
            parsed_f = extract_json_new(llm_response_final)
            if parsed_f is None:
                logger.warning(f"Failed to parse JSON for {service}, using minimal stub")
                parsed_f = minimal_stub(feature, service)
            if 'language' not in parsed_f or not parsed_f['language']:
                parsed_f['language'] = "python"
            parsed_f['extension'] = get_file_extension(parsed_f['language'])


            service_files[service] = parsed_f
            logger.info(f"Code generated successfully for service: {service}")

        logger.info(f"Code generation completed for all {len(service_files)} services")
        new_state = {
            **state,
            "service_outputs":service_files,
            "codegen_complete":True,
            "codegen_error": ""
            }

        if tool_results:
            new_state["_tool_results"] = {
                name: result.data for name, result in tool_results.items() if result.success
            }
            new_state["_tool_metadata"] = {
                "executed_tools": list(tool_results.keys()),
                "successful_tools": [name for name, result in tool_results.items() if result.success],
                "total_execution_time": sum(r.execution_time for r in tool_results.values())
            }

        if run_id and client:
            try:
                client.update_run(run_id=run_id,outputs={"status":"completed",
                        "new_state":new_state
                })
                logger.info("LangSmith in codegen has updated run.")
            except Exception as e:
                logger.info(f"Langsmith run in codegen finalize failed: {e}")
        
        return new_state
    except Exception as e:
        logger.error(f"Code Generation Agent failed: {str(e)}", exc_info=True)
        err_state = {
            **state,
                "service_outputs":None,
                "codegen_complete":False,
                "codegen_error":str(e)
            
        }
        return err_state
