"""
V8 Kubernetes manifest subsystem (for future cloud migration).

Public API:
    K8sManifestBuilder — generate Namespace, Deployments, Services,
                         HPAs, ConfigMaps, Secrets, Ingress, NetworkPolicies.
"""
from __future__ import annotations

from vpofa6_v8.mlops.k8s.manifests import K8sManifestBuilder

__all__ = ["K8sManifestBuilder"]
