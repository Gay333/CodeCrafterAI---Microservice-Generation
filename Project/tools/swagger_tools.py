"""Swagger Agent Tools"""

from typing import Dict, Any, List
import re
from .base import BaseTool


class OpenAPIValidatorTool(BaseTool):
    """Extracts API endpoints from code and provides OpenAPI structure guidance"""
    
    # HTTP method patterns for different languages
    METHOD_PATTERNS = {
        "java": {
            "GET": r'@GetMapping\s*\(\s*["\']([^"\']+)["\']',
            "POST": r'@PostMapping\s*\(\s*["\']([^"\']+)["\']',
            "PUT": r'@PutMapping\s*\(\s*["\']([^"\']+)["\']',
            "DELETE": r'@DeleteMapping\s*\(\s*["\']([^"\']+)["\']',
            "PATCH": r'@PatchMapping\s*\(\s*["\']([^"\']+)["\']',
        },
        "python": {
            "GET": r'@(?:app|router|api)\.get\s*\(\s*["\']([^"\']+)["\']',
            "POST": r'@(?:app|router|api)\.post\s*\(\s*["\']([^"\']+)["\']',
            "PUT": r'@(?:app|router|api)\.put\s*\(\s*["\']([^"\']+)["\']',
            "DELETE": r'@(?:app|router|api)\.delete\s*\(\s*["\']([^"\']+)["\']',
            "PATCH": r'@(?:app|router|api)\.patch\s*\(\s*["\']([^"\']+)["\']',
        },
        "node.js": {
            "GET": r'(?:router|app)\.get\s*\(\s*["\']([^"\']+)["\']',
            "POST": r'(?:router|app)\.post\s*\(\s*["\']([^"\']+)["\']',
            "PUT": r'(?:router|app)\.put\s*\(\s*["\']([^"\']+)["\']',
            "DELETE": r'(?:router|app)\.delete\s*\(\s*["\']([^"\']+)["\']',
            "PATCH": r'(?:router|app)\.patch\s*\(\s*["\']([^"\']+)["\']',
        },
        ".net": {
            "GET": r'\[HttpGet\s*\(\s*["\']([^"\']+)["\']',
            "POST": r'\[HttpPost\s*\(\s*["\']([^"\']+)["\']',
            "PUT": r'\[HttpPut\s*\(\s*["\']([^"\']+)["\']',
            "DELETE": r'\[HttpDelete\s*\(\s*["\']([^"\']+)["\']',
            "PATCH": r'\[HttpPatch\s*\(\s*["\']([^"\']+)["\']',
        },
        "go": {
            "GET": r'\.GET\s*\(\s*["\']([^"\']+)["\']',
            "POST": r'\.POST\s*\(\s*["\']([^"\']+)["\']',
            "PUT": r'\.PUT\s*\(\s*["\']([^"\']+)["\']',
            "DELETE": r'\.DELETE\s*\(\s*["\']([^"\']+)["\']',
            "PATCH": r'\.PATCH\s*\(\s*["\']([^"\']+)["\']',
        }
    }
    
    def __init__(self, timeout: float = 15.0):
        super().__init__(timeout=timeout, name="OpenAPIValidatorTool")
    
    def _execute(self, controller_code: str, language: str, service_name: str, **kwargs) -> Dict[str, Any]:
        # Extract endpoints
        endpoints = self._extract_endpoints(controller_code, language)
        
        # Generate OpenAPI structure
        openapi_structure = self._generate_openapi_structure(
            endpoints, service_name
        )
        
        # Validate structure
        validation_results = self._validate_openapi_structure(openapi_structure)
        
        return {
            "service_name": service_name,
            "endpoints": endpoints,
            "openapi_structure": openapi_structure,
            "validation": validation_results,
            "endpoint_count": len(endpoints)
        }
    
    def _extract_endpoints(
        self,
        code: str,
        language: str
    ) -> List[Dict[str, Any]]:
        """Extract API endpoints from controller code"""
        lang_lower = language.lower().strip()
        patterns = self.METHOD_PATTERNS.get(lang_lower, self.METHOD_PATTERNS["python"])
        
        endpoints = []
        
        for method, pattern in patterns.items():
            matches = re.finditer(pattern, code, re.IGNORECASE)
            for match in matches:
                path = match.group(1)
                
                # Extract path parameters
                path_params = re.findall(r'\{([^}]+)\}', path)
                
                endpoint = {
                    "method": method,
                    "path": path,
                    "path_parameters": path_params,
                    "description": self._infer_description(method, path)
                }
                
                endpoints.append(endpoint)
        
        return endpoints
    
    def _infer_description(self, method: str, path: str) -> str:
        """Infer endpoint description from method and path"""
        # Extract resource name from path
        parts = [p for p in path.split('/') if p and not p.startswith('{')]
        resource = parts[-1] if parts else "resource"
        
        descriptions = {
            "GET": f"Retrieve {resource}",
            "POST": f"Create new {resource}",
            "PUT": f"Update {resource}",
            "DELETE": f"Delete {resource}",
            "PATCH": f"Partially update {resource}"
        }
        
        return descriptions.get(method, f"{method} {resource}")
    
    def _generate_openapi_structure(
        self,
        endpoints: List[Dict[str, Any]],
        service_name: str
    ) -> Dict[str, Any]:
        """Generate OpenAPI 3.0 structure"""
        paths = {}
        
        for endpoint in endpoints:
            path = endpoint["path"]
            method = endpoint["method"].lower()
            
            if path not in paths:
                paths[path] = {}
            
            # Generate operation object
            operation = {
                "summary": endpoint["description"],
                "description": endpoint["description"],
                "operationId": self._generate_operation_id(method, path),
                "responses": {
                    "200": {
                        "description": "Successful response",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object"
                                }
                            }
                        }
                    },
                    "400": {
                        "description": "Bad request"
                    },
                    "500": {
                        "description": "Internal server error"
                    }
                }
            }
            
            # Add path parameters if present
            if endpoint["path_parameters"]:
                operation["parameters"] = [
                    {
                        "name": param,
                        "in": "path",
                        "required": True,
                        "schema": {
                            "type": "string"
                        }
                    }
                    for param in endpoint["path_parameters"]
                ]
            
            # Add request body for POST, PUT, PATCH
            if method in ["post", "put", "patch"]:
                operation["requestBody"] = {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object"
                            }
                        }
                    }
                }
            
            paths[path][method] = operation
        
        return {
            "openapi": "3.0.0",
            "info": {
                "title": f"{service_name} API",
                "version": "1.0.0",
                "description": f"API documentation for {service_name}"
            },
            "paths": paths
        }
    
    def _generate_operation_id(self, method: str, path: str) -> str:
        """Generate operation ID from method and path"""
        # Remove path parameters and special characters
        clean_path = re.sub(r'\{[^}]+\}', '', path)
        clean_path = re.sub(r'[^a-zA-Z0-9/]', '', clean_path)
        parts = [p for p in clean_path.split('/') if p]
        
        if parts:
            resource = ''.join(word.capitalize() for word in parts)
            return f"{method}{resource}"
        else:
            return f"{method}Resource"
    
    def _validate_openapi_structure(
        self,
        structure: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate OpenAPI structure"""
        issues = []
        warnings = []
        
        # Check required fields
        if "openapi" not in structure:
            issues.append("Missing 'openapi' version field")
        
        if "info" not in structure:
            issues.append("Missing 'info' object")
        else:
            info = structure["info"]
            if "title" not in info:
                issues.append("Missing 'info.title'")
            if "version" not in info:
                issues.append("Missing 'info.version'")
        
        if "paths" not in structure:
            issues.append("Missing 'paths' object")
        elif not structure["paths"]:
            warnings.append("No paths defined")
        
        # Check path structure
        paths = structure.get("paths", {})
        for path, methods in paths.items():
            if not path.startswith('/'):
                warnings.append(f"Path '{path}' should start with '/'")
            
            for method, operation in methods.items():
                if "responses" not in operation:
                    warnings.append(f"Missing responses for {method.upper()} {path}")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "score": self._calculate_quality_score(structure, issues, warnings)
        }
    
    def _calculate_quality_score(
        self,
        structure: Dict[str, Any],
        issues: List[str],
        warnings: List[str]
    ) -> float:
        """Calculate quality score for OpenAPI structure"""
        score = 100.0
        
        # Deduct for issues and warnings
        score -= len(issues) * 20
        score -= len(warnings) * 5
        
        # Bonus for completeness
        paths = structure.get("paths", {})
        if paths:
            # Check for descriptions
            has_descriptions = sum(
                1 for methods in paths.values()
                for op in methods.values()
                if "description" in op
            )
            total_ops = sum(len(methods) for methods in paths.values())
            if total_ops > 0:
                description_ratio = has_descriptions / total_ops
                score += description_ratio * 10
        
        return max(0.0, min(100.0, score))

