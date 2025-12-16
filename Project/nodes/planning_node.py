"""
Planning Node - Async wrapper for planning agent in LangGraph workflow.
"""

from state import CodeCrafterState
from agents.planning_agent import planning_agent as planning_agent_func


async def planning_node(state: CodeCrafterState) -> CodeCrafterState:
    """TODO: Async wrapper for planning_agent to integrate with LangGraph workflow."""

    # TODO: Call planning_agent_func with state parameter
    # TODO: Return the updated state from planning_agent_func
    return await planning_agent_func(state)
    
