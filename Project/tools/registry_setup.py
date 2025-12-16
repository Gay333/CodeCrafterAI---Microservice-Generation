"""Tool Registry Setup - Centralized registry of all available tools"""

from .base import ToolRegistry, ToolCache
from .planning_tools import DomainAnalysisTool, ArchitecturePatternTool, ServiceNamingTool# ArchitectureDiagramTool
from .codegen_tools import CodePatternTool, DatabaseSchemaTool
from .swagger_tools import OpenAPIValidatorTool

# Global instances (lazy initialization)
_global_registry = None
_global_cache = None


def get_global_registry() -> ToolRegistry:
    """Get the global tool registry instance"""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
        # Register all tools
        _global_registry.register(DomainAnalysisTool(timeout=10.0))
        _global_registry.register(ArchitecturePatternTool(timeout=5.0))
        _global_registry.register(ServiceNamingTool(timeout=5.0))
       #_global_registry.register(ArchitectureDiagramTool(timeout=15.0))
        _global_registry.register(CodePatternTool(timeout=5.0))
        _global_registry.register(DatabaseSchemaTool(timeout=10.0))
        _global_registry.register(OpenAPIValidatorTool(timeout=15.0))
    return _global_registry


def get_global_cache() -> ToolCache:
    """Get the global tool cache instance"""
    global _global_cache
    if _global_cache is None:
        _global_cache = ToolCache(default_ttl=300.0)
    return _global_cache

