"""
CodeCrafter AI - Centralized Logging Configuration
Provides comprehensive logging functionality with file and console output.
"""

import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv

load_dotenv()


class CodeCrafterLogger:
    """Centralized logger for CodeCrafter AI application."""

    _loggers = {}
    _initialized = False
    _file_logging_disabled = False
    
    @classmethod
    def _initialize_logging(cls):
        """Initialize logging configuration once."""
        if cls._initialized:
            return

        # Get configuration from environment
        log_level = os.getenv("LOG_LEVEL", "INFO").upper()
        log_dir = os.getenv("LOG_DIR", "logs")

        # Convert to absolute path relative to the Project directory
        # This ensures logs are created in the correct location regardless of working directory
        if not os.path.isabs(log_dir):
            # Get the directory where this logger.py file is located (Project/utils/)
            current_file_dir = os.path.dirname(os.path.abspath(__file__))
            # Go up one level to Project directory
            project_dir = os.path.dirname(current_file_dir)
            # Create absolute path for logs directory
            log_dir = os.path.join(project_dir, log_dir)

        # Create logs directory if it doesn't exist
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception as e:
            # If we can't create the log directory, fall back to console-only logging
            print(f"Warning: Could not create log directory '{log_dir}': {e}")
            print("Falling back to console-only logging")
            cls._file_logging_disabled = True
        
        # Generate timestamp for log file
        timestamp = datetime.now().strftime("%Y%m%d")
        
        # Define log file paths
        cls.main_log_file = os.path.join(log_dir, f"codecrafter_{timestamp}.log")
        cls.error_log_file = os.path.join(log_dir, f"codecrafter_errors_{timestamp}.log")
        cls.agent_log_file = os.path.join(log_dir, f"agents_{timestamp}.log")
        
        # Set log level
        cls.log_level = getattr(logging, log_level, logging.INFO)
        
        cls._initialized = True
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger with the specified name.
        
        Args:
            name: Logger name (typically __name__ of the module)
            
        Returns:
            Configured logger instance
        """
        if name in cls._loggers:
            return cls._loggers[name]
        
        # Initialize logging configuration
        cls._initialize_logging()
        
        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(cls.log_level)
        
        # Prevent duplicate handlers
        if logger.handlers:
            return logger
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        simple_formatter = logging.Formatter(
            fmt='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler (INFO and above) - Always enabled
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)

        # File handlers - Only add if file logging is enabled
        if not cls._file_logging_disabled:
            try:
                # Main log file handler (all levels) - Rotating file handler
                main_file_handler = RotatingFileHandler(
                    cls.main_log_file,
                    maxBytes=10*1024*1024,  # 10MB
                    backupCount=5
                )
                main_file_handler.setLevel(logging.DEBUG)
                main_file_handler.setFormatter(detailed_formatter)
                logger.addHandler(main_file_handler)

                # Error log file handler (ERROR and above)
                error_file_handler = RotatingFileHandler(
                    cls.error_log_file,
                    maxBytes=10*1024*1024,  # 10MB
                    backupCount=5
                )
                error_file_handler.setLevel(logging.ERROR)
                error_file_handler.setFormatter(detailed_formatter)
                logger.addHandler(error_file_handler)

                # Agent-specific log file for agent modules
                if 'agent' in name.lower():
                    agent_file_handler = RotatingFileHandler(
                        cls.agent_log_file,
                        maxBytes=10*1024*1024,  # 10MB
                        backupCount=5
                    )
                    agent_file_handler.setLevel(logging.DEBUG)
                    agent_file_handler.setFormatter(detailed_formatter)
                    logger.addHandler(agent_file_handler)
            except Exception as e:
                # If file handler creation fails, log to console only
                print(f"Warning: Could not create file handlers: {e}")
                print("Continuing with console-only logging")
        
        # Store logger
        cls._loggers[name] = logger
        
        return logger


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get a logger.
    
    Args:
        name: Logger name (typically __name__ of the module)
        
    Returns:
        Configured logger instance
        
    Example:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Application started")
    """
    return CodeCrafterLogger.get_logger(name)


# Create a default logger for the utils module
logger = get_logger(__name__)

