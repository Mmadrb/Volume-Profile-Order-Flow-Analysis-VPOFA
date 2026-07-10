"""
V8 MLOps subsystem — observability, CI/CD, Docker, K8s, monitoring, retrain.

Public API:
    StructuredLogger, MetricsCollector, Tracer, AlertManager   — observability.
    CIPipeline                                                  — CI/CD runner.
    DockerfileBuilder, DockerComposeBuilder                     — Docker.
    K8sManifestBuilder                                          — Kubernetes.
    DashboardBuilder, AlertRulesBuilder                         — monitoring.
    AutoRetrainer                                               — retraining.
"""
from __future__ import annotations

from vpofa6_v8.mlops.cicd import CIPipeline, CIRunResult, GitHubActionsGenerator
from vpofa6_v8.mlops.docker import DockerComposeBuilder, DockerfileBuilder
from vpofa6_v8.mlops.k8s import K8sManifestBuilder
from vpofa6_v8.mlops.monitoring import AlertRulesBuilder, DashboardBuilder
from vpofa6_v8.mlops.observability import (
    Alert,
    AlertLevel,
    AlertManager,
    MetricsCollector,
    SpanContext,
    StructuredLogger,
    Tracer,
    default_logger,
    get_logger,
)
from vpofa6_v8.mlops.retrain import AutoRetrainer, RetrainResult, RetrainingPipeline

__all__ = [
    "Alert",
    "AlertLevel",
    "AlertManager",
    "AlertRulesBuilder",
    "AutoRetrainer",
    "CIPipeline",
    "CIRunResult",
    "DashboardBuilder",
    "DockerComposeBuilder",
    "DockerfileBuilder",
    "GitHubActionsGenerator",
    "K8sManifestBuilder",
    "MetricsCollector",
    "RetrainResult",
    "RetrainingPipeline",
    "SpanContext",
    "StructuredLogger",
    "Tracer",
    "default_logger",
    "get_logger",
]
