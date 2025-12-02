"""Structured logging configuration."""

import logging
import sys
from typing import Any

import structlog
from structlog.typing import Processor

from .config import settings


def setup_logging() -> None:
    """Configure structured logging for the application."""
    # Set up standard library logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )

    # Configure structlog processors
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    # Development: pretty console output; Production: JSON
    if settings.log_level.upper() == "DEBUG":
        processors: list[Processor] = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True)
        ]
    else:
        processors = shared_processors + [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = __name__, **initial_values: Any) -> structlog.BoundLogger:
    """Get a configured logger instance.

    Args:
        name: Logger name (typically module name)
        **initial_values: Initial context values to bind

    Returns:
        Configured structlog BoundLogger
    """
    return structlog.get_logger(name).bind(**initial_values)


# Initialize logging on module import
setup_logging()
