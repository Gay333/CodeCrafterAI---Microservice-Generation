"""
Tool Wrapper Utilities

Provides utilities for integrating tools with agents while maintaining
backward compatibility.
"""

from typing import Any, Dict, List, Optional
from .base import ToolRegistry, ToolResult, ToolCache
from utils.logger import get_logger

logger = get_logger(__name__)


class AgentToolWrapper:
    """
    Wrapper for integrating tools with agent functions.
    Provides caching and non-breaking state enhancement.
    """

    def __init__(self, registry: ToolRegistry, cache: Optional[ToolCache] = None):
        self.registry = registry
        self.cache = cache or ToolCache()
        self.logger = get_logger("tools.AgentToolWrapper")
    
    def execute_tools_for_agent(
        self,
        tool_configs: List[Dict[str, Any]],
        parallel: bool = True
    ) -> Dict[str, ToolResult]:
        """Execute tools with caching support"""
        results = {}
        configs_to_execute = []

        # Check cache
        for config in tool_configs:
            tool_name = config.get('tool_name')
            params = config.get('params', {})

            cached_data = self.cache.get(tool_name, params)
            if cached_data is not None:
                results[tool_name] = ToolResult(
                    success=True,
                    data=cached_data,
                    execution_time=0.0,
                    metadata={"cached": True, "tool_name": tool_name}
                )
            else:
                configs_to_execute.append(config)

        # Execute non-cached tools
        if configs_to_execute:
            executed = (self.registry.execute_parallel(configs_to_execute) if parallel
                       else self.registry.execute_sequential(configs_to_execute))

            # Cache successful results
            for config in configs_to_execute:
                tool_name = config.get('tool_name')
                params = config.get('params', {})
                result = executed.get(tool_name)
                if result and result.success:
                    self.cache.set(tool_name, params, result.data)

            results.update(executed)

        return results

