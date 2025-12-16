from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from typing import Dict, Callable, Optional
import os
from state import CodeCrafterState, slugify, write_all_outputs
from utils.logger import get_logger
from langsmith import traceable,Client
client = Client()
from agents.planning_agent import planning_agent
from agents.codegen_agent import codegen_agent
from agents.swagger_agent import swagger_agent
from agents.test_agent import generate_tests

# Initialize logger
logger = get_logger(__name__)


def create_codecrafter_graph():
    """TODO: Create LangGraph StateGraph with 4 sequential nodes: planning -> codegen -> swagger -> tests."""

    logger.info("Creating CodeCrafter workflow graph")

    graph = StateGraph(CodeCrafterState)
    

    graph.add_node("planning",planning_agent)
    graph.add_node("codegen",codegen_agent)
    graph.add_node("swagger",swagger_agent)
    graph.add_node("tests",generate_tests)

    graph.set_entry_point("planning")
    graph.add_edge("planning","codegen")
    graph.add_edge("codegen","swagger")
    graph.add_edge("swagger","tests")
    graph.set_finish_point("tests")

    logger.debug("Graph created with 4 nodes: planning -> codegen -> swagger -> tests")
    return graph.compile()



def run_all_agents(user_story: str, language: str, progress_callback: Optional[Callable[[int, str], None]] = None) -> Dict:
    """TODO: Execute CodeCrafter workflow, manage output directory, and return complete results."""

    logger.info(f"Starting workflow execution for language: {language}")
    logger.debug(f"User story length: {len(user_story)} characters")

    state:CodeCrafterState =  {

        "user_story":user_story,
        "language":language,
        "features":[],
        "services":[],
        "architecture_hints":{},
        "architecture_config":{},
        "planning_error":"",
        "service_outputs":{},
        "codegen_error":"",
        "swagger_outputs":{},
        "swagger_error":"",
        "test_outputs":{},
        "test_error":"",
        "output_base": "output",
        "output_dir":"",
        "planning_complete":False,
        "codegen_complete":False,
        "swagger_complete": False,
        "tests_complete": False,
        "error_occurred": False
    }

    try:
        logger.info("Invoking agent workflow graph")

        # Step 1: Planning (20%)
        if progress_callback:
            progress_callback(20, "Step 1/4: Planning - Analyzing user story and extracting features")

        # Execute agents step by step to track progress
        # Step 1: Planning
        state = planning_agent(state)
        if progress_callback:
            progress_callback(40, "Step 2/4: Code Generation - Generating controller, service, and model code")

        # Step 2: Code Generation
        state = codegen_agent(state)
        if progress_callback:
            progress_callback(60, "Step 3/4: Swagger Documentation - Generating OpenAPI specifications")

        # Step 3: Swagger
        state = swagger_agent(state)
        if progress_callback:
            progress_callback(80, "Step 4/4: Test Generation - Creating unit tests")

        # Step 4: Tests
        state = generate_tests(state)
        if progress_callback:
            progress_callback(90, "Finalizing - Writing outputs to disk")

        logger.info("Agent workflow completed successfully")

        folder = slugify(user_story)
        output_dir = os.path.join(state["output_base"],folder)
        state['output_dir'] = output_dir

        logger.info(f"Writing outputs to directory: {output_dir}")
        write_all_outputs(
            output_dir=output_dir,
            service_outputs=state['service_outputs'],
            swagger_outputs=state['swagger_outputs'],
            test_outputs=state['test_outputs'],
        )
        logger.info("All outputs written successfully")

        if progress_callback:
            progress_callback(100, "Complete - All files generated successfully")

        result = {
            **state,
            "code":state['service_outputs'],
            "swagger":state['swagger_outputs'],
            "tests":state['test_outputs'],
            "arch":state['architecture_config']
        }

        logger.info(f"Workflow completed. Generated {len(state.get('service_outputs', {}))} services")
        return result

    except Exception as e:
        logger.error(f"Error in workflow execution: {str(e)}", exc_info=True)
        raise
