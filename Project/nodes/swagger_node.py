"""
Swagger Node - Async wrapper for swagger agent in LangGraph workflow.
"""

from state import CodeCrafterState
from agents.swagger_agent import swagger_agent as swagger_agent_func


async def swagger_node(state: CodeCrafterState) -> CodeCrafterState:
    """TODO: Async wrapper for swagger_agent to integrate with LangGraph workflow."""

    # TODO: Call swagger_agent_func with state parameter
    # TODO: Return the updated state from swagger_agent_func
    return await swagger_agent_func(state)


