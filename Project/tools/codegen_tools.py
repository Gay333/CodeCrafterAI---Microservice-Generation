"""Code Generation Agent Tools"""

from typing import Dict, Any, List, Optional
from .base import BaseTool


class CodePatternTool(BaseTool):
    """Provides language-specific code patterns and best practices"""
    
    LANGUAGE_PATTERNS = {
        "java": {
            "framework": "Spring Boot",
            "patterns": {
                "controller": "Use @RestController and @RequestMapping annotations",
                "service": "Use @Service annotation with interface-based design",
                "model": "Use JPA @Entity annotations with proper relationships",
                "error_handling": "Use @ControllerAdvice for global exception handling",
                "validation": "Use javax.validation annotations (@NotNull, @Valid, etc.)",
                "dependency_injection": "Use constructor injection with @Autowired"
            },
            "best_practices": [
                "Follow SOLID principles",
                "Use DTOs for API responses",
                "Implement proper exception hierarchy",
                "Use Lombok to reduce boilerplate",
                "Follow Java naming conventions (PascalCase for classes)"
            ]
        },
        "python": {
            "framework": "FastAPI or Flask",
            "patterns": {
                "controller": "Use route decorators (@app.get, @app.post)",
                "service": "Use dependency injection with class-based services",
                "model": "Use Pydantic models or SQLAlchemy ORM",
                "error_handling": "Use custom exception classes and exception handlers",
                "validation": "Use Pydantic for request/response validation",
                "dependency_injection": "Use FastAPI Depends() or Flask blueprints"
            },
            "best_practices": [
                "Follow PEP 8 style guide",
                "Use type hints for better code clarity",
                "Implement async/await for I/O operations",
                "Use virtual environments",
                "Follow snake_case naming convention"
            ]
        },
        "node.js": {
            "framework": "Express.js or NestJS",
            "patterns": {
                "controller": "Use Express Router or NestJS Controllers",
                "service": "Use service classes with dependency injection",
                "model": "Use Mongoose schemas or TypeORM entities",
                "error_handling": "Use middleware for centralized error handling",
                "validation": "Use class-validator or Joi for validation",
                "dependency_injection": "Use NestJS DI or manual injection"
            },
            "best_practices": [
                "Use async/await instead of callbacks",
                "Implement proper error handling middleware",
                "Use environment variables for configuration",
                "Follow camelCase naming convention",
                "Use TypeScript for type safety"
            ]
        },
        ".net": {
            "framework": "ASP.NET Core",
            "patterns": {
                "controller": "Use [ApiController] and [Route] attributes",
                "service": "Use interface-based services with DI",
                "model": "Use Entity Framework Core entities",
                "error_handling": "Use middleware and exception filters",
                "validation": "Use Data Annotations and FluentValidation",
                "dependency_injection": "Use built-in DI container"
            },
            "best_practices": [
                "Follow C# coding conventions",
                "Use async/await for I/O operations",
                "Implement repository pattern",
                "Use AutoMapper for object mapping",
                "Follow PascalCase naming convention"
            ]
        },
        "go": {
            "framework": "Gin or Echo",
            "patterns": {
                "controller": "Use handler functions with router groups",
                "service": "Use struct-based services with interfaces",
                "model": "Use struct tags for JSON and database mapping",
                "error_handling": "Return errors explicitly, use custom error types",
                "validation": "Use validator package or custom validation",
                "dependency_injection": "Use constructor injection with interfaces"
            },
            "best_practices": [
                "Follow Go conventions (gofmt, golint)",
                "Use interfaces for abstraction",
                "Handle errors explicitly",
                "Use goroutines for concurrency",
                "Follow PascalCase for exported names"
            ]
        }
    }
    
    def __init__(self, timeout: float = 5.0):
        super().__init__(timeout=timeout, name="CodePatternTool")
    
    def _execute(self, language: str, feature: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        lang_lower = language.lower().strip()
        
        if lang_lower not in self.LANGUAGE_PATTERNS:
            return {
                "language": language,
                "framework": "Generic",
                "patterns": {},
                "best_practices": [
                    "Follow language-specific conventions",
                    "Implement proper error handling",
                    "Use dependency injection",
                    "Write clean, maintainable code"
                ],
                "available": False
            }
        
        patterns = self.LANGUAGE_PATTERNS[lang_lower]
        
        return {
            "language": language,
            "framework": patterns["framework"],
            "patterns": patterns["patterns"],
            "best_practices": patterns["best_practices"],
            "available": True
        }


class DatabaseSchemaTool(BaseTool):
    """Suggests database schemas and entity relationships"""
    
    # Common entity patterns
    ENTITY_PATTERNS = {
        "user": {
            "fields": ["id", "username", "email", "password_hash", "created_at", "updated_at"],
            "indexes": ["email", "username"],
            "relationships": []
        },
        "product": {
            "fields": ["id", "name", "description", "price", "stock", "created_at", "updated_at"],
            "indexes": ["name"],
            "relationships": ["category_id"]
        },
        "order": {
            "fields": ["id", "user_id", "total_amount", "status", "created_at", "updated_at"],
            "indexes": ["user_id", "status"],
            "relationships": ["user_id"]
        },
        "payment": {
            "fields": ["id", "order_id", "amount", "status", "payment_method", "created_at"],
            "indexes": ["order_id", "status"],
            "relationships": ["order_id"]
        },
        "post": {
            "fields": ["id", "user_id", "title", "content", "created_at", "updated_at"],
            "indexes": ["user_id", "created_at"],
            "relationships": ["user_id"]
        },
        "comment": {
            "fields": ["id", "post_id", "user_id", "content", "created_at"],
            "indexes": ["post_id", "user_id"],
            "relationships": ["post_id", "user_id"]
        }
    }
    
    def __init__(self, timeout: float = 10.0):
        super().__init__(timeout=timeout, name="DatabaseSchemaTool")
    
    def _execute(self, features: List[str], services: List[str],
                 architecture_config: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        arch_config = architecture_config or {}
        database = arch_config.get("database", "postgresql")
        
        # Detect entities from features and services
        detected_entities = self._detect_entities(features, services)
        
        # Generate schema for each entity
        schemas = {}
        for entity in detected_entities:
            schema = self._generate_entity_schema(entity, database)
            schemas[entity] = schema
        
        # Detect relationships
        relationships = self._detect_relationships(detected_entities)
        
        return {
            "database": database,
            "entities": detected_entities,
            "schemas": schemas,
            "relationships": relationships,
            "recommendations": self._generate_recommendations(database, len(detected_entities))
        }
    
    def _detect_entities(self, features: List[str], services: List[str]) -> List[str]:
        """Detect entity names from features and services"""
        entities = set()
        
        # Extract from services (e.g., "UserService" -> "user")
        for service in services:
            entity = service.lower().replace("service", "").strip()
            if entity:
                entities.add(entity)
        
        # Extract from features
        for feature in features:
            feature_lower = feature.lower()
            # Check for known patterns
            for pattern in self.ENTITY_PATTERNS.keys():
                if pattern in feature_lower:
                    entities.add(pattern)
        
        return sorted(list(entities))
    
    def _generate_entity_schema(self, entity: str, database: str) -> Dict[str, Any]:
        """Generate schema for a single entity"""
        # Use pattern if available, otherwise create generic schema
        if entity in self.ENTITY_PATTERNS:
            pattern = self.ENTITY_PATTERNS[entity]
            return {
                "table_name": f"{entity}s",
                "fields": pattern["fields"],
                "indexes": pattern["indexes"],
                "relationships": pattern["relationships"]
            }
        else:
            return {
                "table_name": f"{entity}s",
                "fields": ["id", "name", "created_at", "updated_at"],
                "indexes": ["name"],
                "relationships": []
            }
    
    def _detect_relationships(self, entities: List[str]) -> List[Dict[str, str]]:
        """Detect common relationships between entities"""
        relationships = []
        
        # Common relationship patterns
        if "user" in entities and "order" in entities:
            relationships.append({
                "from": "order",
                "to": "user",
                "type": "many-to-one",
                "description": "Each order belongs to a user"
            })
        
        if "order" in entities and "payment" in entities:
            relationships.append({
                "from": "payment",
                "to": "order",
                "type": "one-to-one",
                "description": "Each payment is for one order"
            })
        
        if "user" in entities and "post" in entities:
            relationships.append({
                "from": "post",
                "to": "user",
                "type": "many-to-one",
                "description": "Each post belongs to a user"
            })
        
        if "post" in entities and "comment" in entities:
            relationships.append({
                "from": "comment",
                "to": "post",
                "type": "many-to-one",
                "description": "Each comment belongs to a post"
            })
        
        return relationships
    
    def _generate_recommendations(self, database: str, num_entities: int) -> List[str]:
        """Generate database-specific recommendations"""
        recommendations = []
        
        if database.lower() == "postgresql":
            recommendations.extend([
                "Use UUID for primary keys for better distribution",
                "Create indexes on foreign keys",
                "Use JSONB for flexible schema fields",
                "Implement proper constraints (NOT NULL, UNIQUE, etc.)"
            ])
        elif database.lower() == "mongodb":
            recommendations.extend([
                "Use embedded documents for one-to-few relationships",
                "Use references for one-to-many relationships",
                "Create compound indexes for common queries",
                "Consider sharding for large collections"
            ])
        
        if num_entities > 5:
            recommendations.append("Consider database per service pattern for microservices")
        
        return recommendations

