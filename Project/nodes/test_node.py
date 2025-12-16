"""
Test Generation Node - Async wrapper for test agent in LangGraph workflow.
"""

from state import CodeCrafterState
from agents.test_agent import generate_tests as generate_tests_func


async def test_node(state: CodeCrafterState) -> CodeCrafterState:
    """TODO: Async wrapper for generate_tests function to integrate with LangGraph workflow."""

    # TODO: Call generate_tests_func with state parameter
    # TODO: Return the updated state from generate_tests_func

    return await generate_tests_func(state)
