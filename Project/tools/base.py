"""
Base Tool Infrastructure

Provides the foundation for all tools in the CodeCraft system.
Includes base classes, result types, caching, and tool registry.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from dataclasses import dataclass, field
import time
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ToolResult:
    """
    Represents the result of a tool execution.
    
    Attributes:
        success: Whether the tool executed successfully
        data: The result data from the tool
        error: Error message if execution failed
        execution_time: Time taken to execute the tool in seconds
        metadata: Additional metadata about the execution
    """
    success: bool
    data: Any = None
    error: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __bool__(self):
        """Allow ToolResult to be used in boolean context"""
        return self.success


class BaseTool(ABC):
    """
    Abstract base class for all tools.
    
    Provides common functionality:
    - Timeout protection
    - Error handling and isolation
    - Execution timing
    - Logging
    """
    
    def __init__(self, timeout: float = 30.0, name: Optional[str] = None):
        """
        Initialize the tool.
        
        Args:
            timeout: Maximum execution time in seconds (default: 30s)
            name: Optional custom name for the tool
        """
        self.timeout = timeout
        self.name = name or self.__class__.__name__
        self.logger = get_logger(f"tools.{self.name}")
    
    @abstractmethod
    def _execute(self, **kwargs) -> Any:
        """
        Execute the tool's core logic.
        
        This method must be implemented by subclasses.
        
        Args:
            **kwargs: Tool-specific parameters
            
        Returns:
            Tool-specific result data
        """
        pass
    
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with timeout protection and error handling.
        
        Args:
            **kwargs: Tool-specific parameters
            
        Returns:
            ToolResult containing execution results
        """
        start_time = time.time()
        self.logger.info(f"Executing tool: {self.name}")
        
        try:
            # Execute with timeout protection
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._execute, **kwargs)
                try:
                    result = future.result(timeout=self.timeout)
                    execution_time = time.time() - start_time
                    
                    self.logger.info(
                        f"Tool {self.name} completed successfully in {execution_time:.2f}s"
                    )
                    
                    return ToolResult(
                        success=True,
                        data=result,
                        execution_time=execution_time,
                        metadata={"tool_name": self.name}
                    )
                    
                except TimeoutError:
                    execution_time = time.time() - start_time
                    error_msg = f"Tool {self.name} timed out after {self.timeout}s"
                    self.logger.error(error_msg)
                    
                    return ToolResult(
                        success=False,
                        error=error_msg,
                        execution_time=execution_time,
                        metadata={"tool_name": self.name, "timeout": True}
                    )
                    
        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"Tool {self.name} failed: {str(e)}"
            self.logger.error(error_msg, exc_info=True)
            
            return ToolResult(
                success=False,
                error=error_msg,
                execution_time=execution_time,
                metadata={
                    "tool_name": self.name,
                    "exception_type": type(e).__name__,
                    "traceback": traceback.format_exc()
                }
            )
    
    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name}, timeout={self.timeout})"


class ToolRegistry:
    """
    Registry for managing and executing multiple tools.
    
    Supports:
    - Tool registration and retrieval
    - Parallel execution of independent tools
    - Batch execution with error isolation
    """
    
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self.logger = get_logger("tools.ToolRegistry")
    
    def register(self, tool: BaseTool, name: Optional[str] = None) -> None:
        """
        Register a tool in the registry.
        
        Args:
            tool: The tool instance to register
            name: Optional custom name (defaults to tool.name)
        """
        tool_name = name or tool.name
        self._tools[tool_name] = tool
        self.logger.debug(f"Registered tool: {tool_name}")
    
    def get(self, name: str) -> Optional[BaseTool]:
        """
        Retrieve a tool by name.
        
        Args:
            name: The tool name
            
        Returns:
            The tool instance or None if not found
        """
        return self._tools.get(name)
    
    def execute_parallel(
        self,
        tool_configs: List[Dict[str, Any]],
        max_workers: int = 5
    ) -> Dict[str, ToolResult]:
        """
        Execute multiple tools in parallel.
        
        Args:
            tool_configs: List of dicts with 'tool_name' and 'params' keys
            max_workers: Maximum number of parallel workers
            
        Returns:
            Dict mapping tool names to their results
        """
        self.logger.info(f"Executing {len(tool_configs)} tools in parallel")
        results = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tool executions
            future_to_config = {}
            for config in tool_configs:
                tool_name = config.get('tool_name')
                params = config.get('params', {})
                tool = self.get(tool_name)
                
                if tool:
                    future = executor.submit(tool.execute, **params)
                    future_to_config[future] = tool_name
                else:
                    self.logger.warning(f"Tool not found: {tool_name}")
                    results[tool_name] = ToolResult(
                        success=False,
                        error=f"Tool not found: {tool_name}"
                    )
            
            # Collect results as they complete
            for future in as_completed(future_to_config):
                tool_name = future_to_config[future]
                try:
                    result = future.result()
                    results[tool_name] = result
                except Exception as e:
                    self.logger.error(f"Error executing {tool_name}: {e}")
                    results[tool_name] = ToolResult(
                        success=False,
                        error=str(e)
                    )
        
        self.logger.info(
            f"Parallel execution completed: "
            f"{sum(1 for r in results.values() if r.success)}/{len(results)} successful"
        )
        return results
    
    def execute_sequential(
        self,
        tool_configs: List[Dict[str, Any]]
    ) -> Dict[str, ToolResult]:
        """
        Execute multiple tools sequentially.
        
        Args:
            tool_configs: List of dicts with 'tool_name' and 'params' keys
            
        Returns:
            Dict mapping tool names to their results
        """
        self.logger.info(f"Executing {len(tool_configs)} tools sequentially")
        results = {}
        
        for config in tool_configs:
            tool_name = config.get('tool_name')
            params = config.get('params', {})
            tool = self.get(tool_name)
            
            if tool:
                results[tool_name] = tool.execute(**params)
            else:
                self.logger.warning(f"Tool not found: {tool_name}")
                results[tool_name] = ToolResult(
                    success=False,
                    error=f"Tool not found: {tool_name}"
                )
        
        return results
    
    def list_tools(self) -> List[str]:
        """Get list of all registered tool names"""
        return list(self._tools.keys())
    
    def __repr__(self):
        return f"ToolRegistry(tools={len(self._tools)})"


@dataclass
class CacheEntry:
    """Cached tool result with expiration"""
    data: Any
    timestamp: float
    ttl: float

    def is_expired(self) -> bool:
        return self.ttl > 0 and (time.time() - self.timestamp) > self.ttl


class ToolCache:
    """
    In-memory cache for tool results with TTL support.
    """

    def __init__(self, default_ttl: float = 300.0):
        self._cache: Dict[str, CacheEntry] = {}
        self.default_ttl = default_ttl
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _generate_key(tool_name: str, params: Dict[str, Any]) -> str:
        """Generate cache key from tool name and parameters"""
        sorted_params = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(f"{tool_name}:{sorted_params}".encode()).hexdigest()

    def get(self, tool_name: str, params: Dict[str, Any]) -> Optional[Any]:
        """Retrieve cached result if available and not expired"""
        key = self._generate_key(tool_name, params)
        entry = self._cache.get(key)

        if entry is None or entry.is_expired():
            if entry:
                del self._cache[key]
            self.misses += 1
            return None

        self.hits += 1
        return entry.data

    def set(self, tool_name: str, params: Dict[str, Any], data: Any, ttl: Optional[float] = None) -> None:
        """Store result in cache"""
        key = self._generate_key(tool_name, params)
        self._cache[key] = CacheEntry(
            data=data,
            timestamp=time.time(),
            ttl=ttl if ttl is not None else self.default_ttl
        )

    def clear(self) -> None:
        """Clear all cache entries"""
        self._cache.clear()
        self.hits = 0
        self.misses = 0

