"""
Code Generation Node - Async wrapper for codegen agent in LangGraph workflow.
"""

from state import CodeCrafterState
from agents.codegen_agent import codegen_agent as codegen_agent_func
import asyncio
from functools import partial


async def codegen_node(state: CodeCrafterState) -> CodeCrafterState:
    """ Async wrapper for codegen_agent to integrate with LangGraph workflow."""

    # TODO: Call codegen_agent_func with state parameter
    # TODO: Return the updated state from codegen_agent_func
    
    #pass
    updated = await codegen_agent_func(state)
    return updated
