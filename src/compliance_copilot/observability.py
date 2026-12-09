"""Structured logging (structlog) and OpenTelemetry tracing helpers."""

from __future__ import annotations

import importlib
import logging
from typing import Any
from urllib.parse import urlparse

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Tracer

from compliance_copilot.config import SovereigntyViolationError
from compliance_copilot.domain.models import SovereignMode

_LOCAL_OTLP_HOSTS = frozenset(
    {"localhost", "127.0.0.1", "::1", "model-service", "test", "testserver"}
)


def _validate_otlp_endpoint(otlp_endpoint: str, sovereign_mode: SovereignMode) -> None:
    normalized = otlp_endpoint.strip().lower()
    parsed = urlparse(normalized)
    host = parsed.hostname or (
        normalized.split("/")[0].split(":")[0] if "://" not in normalized else ""
    )
    if (
        host.startswith(("us.", "global."))
        or "://us." in normalized
        or "://global." in normalized
    ):
        raise SovereigntyViolationError(
            f"Cross-region OTLP endpoint {otlp_endpoint!r} violates "
            "Canadian sovereignty constraints."
        )
    if sovereign_mode == SovereignMode.ENCLAVE and host not in _LOCAL_OTLP_HOSTS:
        raise SovereigntyViolationError(
            f"External OTLP endpoint {otlp_endpoint!r} is forbidden in SOVEREIGN_MODE=enclave."
        )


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


def init_tracing(
    service_name: str,
    otlp_endpoint: str | None = None,
    sovereign_mode: SovereignMode = SovereignMode.ENCLAVE,
) -> Tracer:
    """Configure OpenTelemetry TracerProvider without external telemetry unless configured."""
    endpoint = otlp_endpoint.strip() if otlp_endpoint else None
    if endpoint:
        _validate_otlp_endpoint(endpoint, sovereign_mode)

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if endpoint:
        try:
            otlp_mod: Any = importlib.import_module(
                "opentelemetry.exporter.otlp.proto.http.trace_exporter"
            )
            export_mod: Any = importlib.import_module("opentelemetry.sdk.trace.export")
            exporter = otlp_mod.OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(export_mod.BatchSpanProcessor(exporter))
        except ImportError:
            structlog.get_logger(__name__).warning(
                "otlp_exporter_unavailable",
                otlp_endpoint=endpoint,
            )

    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)
