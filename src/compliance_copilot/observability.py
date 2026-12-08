"""Structured logging (structlog) and OpenTelemetry tracing helpers."""

from __future__ import annotations

import importlib
import logging
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Tracer


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog JSON rendering with contextvars correlation."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=level, force=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def init_tracing(service_name: str, otlp_endpoint: str | None = None) -> Tracer:
    """Configure OpenTelemetry TracerProvider without external telemetry unless configured."""
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        try:
            otlp_mod: Any = importlib.import_module(
                "opentelemetry.exporter.otlp.proto.http.trace_exporter"
            )
            export_mod: Any = importlib.import_module("opentelemetry.sdk.trace.export")
            exporter = otlp_mod.OTLPSpanExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(export_mod.BatchSpanProcessor(exporter))
        except ImportError:
            structlog.get_logger(__name__).warning(
                "otlp_exporter_unavailable",
                otlp_endpoint=otlp_endpoint,
            )

    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)
