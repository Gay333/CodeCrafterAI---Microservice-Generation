"""Planning Agent Tools"""

from typing import Dict, Any, List
import re
from .base import BaseTool, ToolResult
import base64
import requests
import time
import os
from datetime import datetime
import traceback
import logging
from google import genai
logger = logging.getLogger(__name__)
from PIL import Image, ImageDraw, ImageFont


# class ArchitectureDiagramTool(BaseTool):
#     def _execute(self, services, architecture_config, **kwargs):
#         start = time.time()
#         try:
#             from PIL import Image, ImageDraw, ImageFont
#             import math

#             # -------- 1. Create blank image --------
#             width, height = 1200, max(600, 100 + len(services) * 80)
#             img = Image.new("RGB", (width, height), color="white")
#             draw = ImageDraw.Draw(img)
#             font = ImageFont.load_default()

#             # -------- 2. Define dynamic positions --------
#             nodes = {}
#             y_start = 50
#             spacing_y = 80

#             # Center components
#             nodes['API'] = (500, y_start)
#             nodes['DISC'] = (500, y_start + spacing_y)
#             nodes['DB'] = (850, y_start + spacing_y)
#             nodes['CACHE'] = (500, y_start + 2*spacing_y)
#             nodes['MSG'] = (850, y_start + 2*spacing_y)

#             # Service nodes dynamically spaced
#             for i, svc in enumerate(services):
#                 nodes[f"S{i}"] = (150, y_start + i*spacing_y)

#             box_size = (150, 50)

#             # -------- 3. Draw boxes --------
#             def draw_box(name, text, pos, box_size=box_size, fill="lightblue"):
#                 x, y = pos
#                 x0, y0 = x, y
#                 x1, y1 = x + box_size[0], y + box_size[1]
#                 draw.rectangle([x0, y0, x1, y1], fill=fill, outline="black", width=2)
#                 draw.text((x0 + 10, y0 + 15), text, fill="black", font=font)

#             # Main components
#             draw_box("API", f"API Gateway\n{architecture_config.get('api_gateway')}", nodes['API'])
#             draw_box("DISC", f"Service Discovery\n{architecture_config.get('service_discovery')}", nodes['DISC'])
#             draw_box("DB", f"Database\n{architecture_config.get('database')}", nodes['DB'])
#             draw_box("CACHE", f"Cache\n{architecture_config.get('cache')}", nodes['CACHE'])
#             draw_box("MSG", f"Messaging\n{architecture_config.get('messaging')}", nodes['MSG'])

#             # Services
#             for i, svc in enumerate(services):
#                 draw_box(f"S{i}", svc, nodes[f"S{i}"])

#             # -------- 4. Draw edge-to-edge arrows --------
#             def draw_arrow_edge(start_box, end_box, box_size=box_size):
#                 x0, y0 = start_box
#                 x1, y1 = end_box
#                 w, h = box_size

#                 # Centers
#                 cx0, cy0 = x0 + w/2, y0 + h/2
#                 cx1, cy1 = x1 + w/2, y1 + h/2

#                 dx = cx1 - cx0
#                 dy = cy1 - cy0

#                 # Scale factor to reach box edge
#                 if abs(dx) > abs(dy):
#                     factor = w/2 / abs(dx)
#                 else:
#                     factor = h/2 / abs(dy)

#                 start = (cx0 + dx*factor, cy0 + dy*factor)
#                 end = (cx1 - dx*factor, cy1 - dy*factor)

#                 # Draw line
#                 draw.line([start, end], fill="black", width=2)

#                 # Arrowhead
#                 arrow_size = 8
#                 angle = math.atan2(end[1]-start[1], end[0]-start[0])
#                 left = (end[0] - arrow_size * math.cos(angle - math.pi/6),
#                         end[1] - arrow_size * math.sin(angle - math.pi/6))
#                 right = (end[0] - arrow_size * math.cos(angle + math.pi/6),
#                          end[1] - arrow_size * math.sin(angle + math.pi/6))
#                 draw.line([end, left], fill="black", width=2)
#                 draw.line([end, right], fill="black", width=2)

#             # Connect nodes
#             for i in range(len(services)):
#                 draw_arrow_edge(nodes[f"S{i}"], nodes['DB'])
#                 draw_arrow_edge(nodes[f"S{i}"], nodes['CACHE'])
#                 draw_arrow_edge(nodes[f"S{i}"], nodes['MSG'])
#                 draw_arrow_edge(nodes['DISC'], nodes[f"S{i}"])
#             draw_arrow_edge(nodes['API'], nodes['DISC'])

#             # -------- 5. Save PNG --------
#             import os, base64
#             from datetime import datetime

#             tool_dir = os.path.dirname(os.path.abspath(__file__))
#             project_root = os.path.abspath(os.path.join(tool_dir, ".."))
#             folder = os.path.join(project_root, "architecture_images")
#             os.makedirs(folder, exist_ok=True)
#             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#             filename = f"architecture_{timestamp}.png"
#             filepath = os.path.join(folder, filename)

#             img.save(filepath)

#             # Convert to base64
#             with open(filepath, "rb") as f:
#                 diagram_base64 = base64.b64encode(f.read()).decode()

#             return ToolResult(
#                 success=True,
#                 data={
#                     "diagram_base64": diagram_base64,
#                     "saved_path": filepath,
#                     "diagram_type": "png"
#                 },
#                 error=None,
#                 execution_time=time.time() - start
#             )

#         except Exception as e:
#             import traceback
#             return ToolResult(
#                 success=False,
#                 data={},
#                 error=str(e) + "\n" + traceback.format_exc(),
#                 execution_time=time.time() - start
#             )


class DomainAnalysisTool(BaseTool):
    """Analyzes user requirements to detect domain patterns"""

    DOMAIN_PATTERNS = {
        "e-commerce": {
            "keywords": [
                "shop", "cart", "checkout", "payment", "product", "inventory",
                "order", "shipping", "catalog", "purchase", "customer", "store"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "ProductService", "CartService", "OrderService",
                    "PaymentService", "InventoryService", "UserService"
                ],
                "database": "postgresql",
                "cache": "redis",
                "messaging": "rabbitmq",
                "patterns": ["CQRS", "Event Sourcing", "Saga Pattern"]
            }
        },
        "social-media": {
            "keywords": [
                "post", "comment", "like", "follow", "friend", "feed",
                "profile", "message", "notification", "share", "timeline"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "UserService", "PostService", "FeedService",
                    "NotificationService", "MessageService", "MediaService"
                ],
                "database": "mongodb",
                "cache": "redis",
                "messaging": "kafka",
                "patterns": ["Event-Driven", "CQRS", "Fan-out"]
            }
        },
        "finance": {
            "keywords": [
                "account", "transaction", "balance", "transfer", "payment",
                "loan", "credit", "debit", "banking", "wallet", "ledger"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "AccountService", "TransactionService", "PaymentService",
                    "LedgerService", "AuthService", "NotificationService"
                ],
                "database": "postgresql",
                "cache": "redis",
                "messaging": "kafka",
                "patterns": ["Event Sourcing", "Saga Pattern", "Two-Phase Commit"]
            }
        },
        "healthcare": {
            "keywords": [
                "patient", "doctor", "appointment", "medical", "prescription",
                "diagnosis", "treatment", "hospital", "clinic", "health record"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "PatientService", "AppointmentService", "DoctorService",
                    "RecordService", "BillingService", "NotificationService"
                ],
                "database": "postgresql",
                "cache": "redis",
                "messaging": "rabbitmq",
                "patterns": ["HIPAA Compliance", "Audit Logging", "Encryption"]
            }
        },
        "education": {
            "keywords": [
                "course", "student", "teacher", "assignment", "grade",
                "enrollment", "class", "lesson", "quiz", "exam", "learning"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "CourseService", "StudentService", "EnrollmentService",
                    "AssignmentService", "GradingService", "NotificationService"
                ],
                "database": "postgresql",
                "cache": "redis",
                "messaging": "rabbitmq",
                "patterns": ["Multi-tenancy", "Role-Based Access"]
            }
        },
        "cms": {
            "keywords": [
                "content", "article", "page", "publish", "draft", "media",
                "author", "category", "tag", "cms", "blog", "editor"
            ],
            "architecture_hints": {
                "recommended_services": [
                    "ContentService", "MediaService", "AuthorService",
                    "PublishingService", "SearchService", "CacheService"
                ],
                "database": "mongodb",
                "cache": "redis",
                "messaging": "rabbitmq",
                "patterns": ["Content Versioning", "CDN Integration", "Search Indexing"]
            }
        }
    }
    
    def __init__(self, timeout: float = 10.0):
        super().__init__(timeout=timeout, name="DomainAnalysisTool")
    
    def _execute(self, user_story: str, **kwargs) -> Dict[str, Any]:
        user_story_lower = user_story.lower()
        domain_scores = {}
        
        # Calculate domain scores based on keyword matches
        for domain, config in self.DOMAIN_PATTERNS.items():
            keywords = config["keywords"]
            matches = sum(1 for keyword in keywords if keyword in user_story_lower)
            if matches > 0:
                domain_scores[domain] = matches
        
        if not domain_scores:
            return {
                "detected_domain": "generic",
                "confidence": 0.0,
                "architecture_hints": {
                    "recommended_services": [],
                    "database": "postgresql",
                    "cache": "redis",
                    "messaging": "rabbitmq",
                    "patterns": ["REST API", "Microservices"]
                }
            }
        
        # Get the domain with highest score
        detected_domain = max(domain_scores, key=domain_scores.get)
        max_score = domain_scores[detected_domain]
        total_keywords = len(self.DOMAIN_PATTERNS[detected_domain]["keywords"])
        confidence = min(max_score / total_keywords, 1.0)
        
        return {
            "detected_domain": detected_domain,
            "confidence": confidence,
            "domain_scores": domain_scores,
            "architecture_hints": self.DOMAIN_PATTERNS[detected_domain]["architecture_hints"]
        }


class ArchitecturePatternTool(BaseTool):
    """Recommends architecture pattern (microservices vs monolith)"""

    def __init__(self, timeout: float = 5.0):
        super().__init__(timeout=timeout, name="ArchitecturePatternTool")

    def _execute(self, features: List[str], services: List[str], user_story: str, **kwargs) -> Dict[str, Any]:
        num_features = len(features)
        num_services = len(services)
        story_length = len(user_story)
        
        # Scoring system
        microservices_score = 0
        monolith_score = 0
        
        # Feature count analysis
        if num_features > 5:
            microservices_score += 2
        elif num_features <= 3:
            monolith_score += 2
        else:
            microservices_score += 1
        
        # Service count analysis
        if num_services > 4:
            microservices_score += 2
        elif num_services <= 2:
            monolith_score += 2
        else:
            microservices_score += 1
        
        # Complexity analysis (based on story length as proxy)
        if story_length > 500:
            microservices_score += 1
        elif story_length < 200:
            monolith_score += 1
        
        # Scalability keywords
        scalability_keywords = [
            "scale", "high traffic", "millions", "distributed",
            "concurrent", "load", "performance"
        ]
        if any(keyword in user_story.lower() for keyword in scalability_keywords):
            microservices_score += 2
        
        # Determine recommendation
        if microservices_score > monolith_score:
            recommendation = "microservices"
            confidence = min(microservices_score / (microservices_score + monolith_score), 1.0)
        else:
            recommendation = "monolith"
            confidence = min(monolith_score / (microservices_score + monolith_score), 1.0)
        
        return {
            "recommendation": recommendation,
            "confidence": confidence,
            "scores": {
                "microservices": microservices_score,
                "monolith": monolith_score
            },
            "reasoning": self._generate_reasoning(
                recommendation, num_features, num_services
            )
        }
    
    def _generate_reasoning(
        self,
        recommendation: str,
        num_features: int,
        num_services: int
    ) -> str:
        """Generate human-readable reasoning for the recommendation"""
        if recommendation == "microservices":
            return (
                f"Microservices architecture recommended due to {num_features} features "
                f"and {num_services} services, suggesting need for independent scaling "
                f"and deployment."
            )
        else:
            return (
                f"Monolith architecture recommended for simpler deployment with "
                f"{num_features} features and {num_services} services."
            )


class ServiceNamingTool(BaseTool):
    """Ensures consistent naming conventions across services"""

    NAMING_CONVENTIONS = {
        "java": "PascalCase", "python": "snake_case", "node.js": "camelCase",
        ".net": "PascalCase", "go": "PascalCase", "ruby": "snake_case",
        "php": "PascalCase", "kotlin": "PascalCase"
    }

    def __init__(self, timeout: float = 5.0):
        super().__init__(timeout=timeout, name="ServiceNamingTool")

    def _execute(self, services: List[str], language: str, **kwargs) -> Dict[str, Any]:
        lang_lower = language.lower().strip()
        convention = self.NAMING_CONVENTIONS.get(lang_lower, "PascalCase")
        
        normalized_services = []
        for service in services:
            normalized = self._normalize_name(service, convention)
            normalized_services.append(normalized)
        
        return {
            "original_services": services,
            "normalized_services": normalized_services,
            "convention": convention,
            "language": language
        }
    
    def _normalize_name(self, name: str, convention: str) -> str:
        """Normalize a single name according to convention"""
        # Remove special characters and split into words
        words = re.findall(r'[A-Za-z][a-z]*|[A-Z]+(?=[A-Z][a-z]|\b)', name)
        if not words:
            words = [name]
        
        if convention == "PascalCase":
            return ''.join(word.capitalize() for word in words)
        elif convention == "camelCase":
            if not words:
                return name
            return words[0].lower() + ''.join(word.capitalize() for word in words[1:])
        elif convention == "snake_case":
            return '_'.join(word.lower() for word in words)
        else:
            return name

