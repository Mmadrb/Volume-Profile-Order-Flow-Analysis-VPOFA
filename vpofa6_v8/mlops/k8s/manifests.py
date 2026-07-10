"""
Kubernetes manifest generator — for future cloud migration.

V8's default deployment is single-host Docker Compose, but every service
is containerised and trivially portable to Kubernetes.  This module
generates the manifests required for cloud migration:

  * Namespace
  * Deployments (one per service)
  * Services (ClusterIP + LoadBalancer for ingress)
  * HorizontalPodAutoscalers (CPU/memory based)
  * ConfigMaps (non-secret config)
  * Secrets template (Base64 placeholders — fill in real values)
  * Ingress (nginx-ingress)
  * NetworkPolicies (zero-trust segmentation)

YAML is generated as a string — no PyYAML dependency.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# Service catalog — name + image + port + replicas + resources.
# Mirrors the Docker Compose topology so the two deployments are interchangeable.
_SERVICE_CATALOG: list[dict[str, Any]] = [
    {
        "name": "vpofa6-api",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 8000,
        "replicas": 2,
        "cpu_req": "250m", "cpu_lim": "2000m",
        "mem_req": "512Mi", "mem_lim": "2Gi",
        "hpa_min": 2, "hpa_max": 6, "hpa_cpu": 70,
    },
    {
        "name": "vpofa6-worker",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 8001,
        "replicas": 2,
        "cpu_req": "250m", "cpu_lim": "2000m",
        "mem_req": "512Mi", "mem_lim": "2Gi",
        "hpa_min": 2, "hpa_max": 8, "hpa_cpu": 75,
    },
    {
        "name": "vpofa6-execution",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 9000,
        "replicas": 1,
        "cpu_req": "500m", "cpu_lim": "2000m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
        "hpa_min": 1, "hpa_max": 3, "hpa_cpu": 60,
    },
    {
        "name": "vpofa6-feature-materializer",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 8002,
        "replicas": 1,
        "cpu_req": "250m", "cpu_lim": "1000m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
    },
    {
        "name": "vpofa6-drift-detector",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 8003,
        "replicas": 1,
        "cpu_req": "250m", "cpu_lim": "1000m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
    },
    {
        "name": "vpofa6-retrain-scheduler",
        "image": "ghcr.io/vpofa6/vpofa6-v8:latest",
        "port": 8004,
        "replicas": 1,
        "cpu_req": "500m", "cpu_lim": "2000m",
        "mem_req": "512Mi", "mem_lim": "2Gi",
    },
    {
        "name": "postgres",
        "image": "postgres:16-alpine",
        "port": 5432,
        "replicas": 1,
        "cpu_req": "250m", "cpu_lim": "1000m",
        "mem_req": "512Mi", "mem_lim": "2Gi",
        "pvc": "10Gi",
    },
    {
        "name": "redis",
        "image": "redis:7-alpine",
        "port": 6379,
        "replicas": 1,
        "cpu_req": "250m", "cpu_lim": "1000m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
        "pvc": "5Gi",
    },
    {
        "name": "mlflow",
        "image": "ghcr.io/mlflow/mlflow:v2.11.3",
        "port": 5000,
        "replicas": 1,
        "cpu_req": "250m", "cpu_lim": "1000m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
    },
    {
        "name": "prometheus",
        "image": "prom/prometheus:latest",
        "port": 9090,
        "replicas": 1,
        "cpu_req": "100m", "cpu_lim": "500m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
        "pvc": "20Gi",
    },
    {
        "name": "grafana",
        "image": "grafana/grafana-oss:latest",
        "port": 3000,
        "replicas": 1,
        "cpu_req": "100m", "cpu_lim": "500m",
        "mem_req": "128Mi", "mem_lim": "512Mi",
        "pvc": "5Gi",
    },
    {
        "name": "jaeger",
        "image": "jaegertracing/all-in-one:latest",
        "port": 16686,
        "replicas": 1,
        "cpu_req": "100m", "cpu_lim": "500m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
    },
    {
        "name": "loki",
        "image": "grafana/loki:latest",
        "port": 3100,
        "replicas": 1,
        "cpu_req": "100m", "cpu_lim": "500m",
        "mem_req": "256Mi", "mem_lim": "1Gi",
        "pvc": "20Gi",
    },
]


class K8sManifestBuilder:
    """
    Generate Kubernetes manifests for cloud migration.

    All manifests are namespace-scoped to ``namespace`` (default
    ``vpofa6-v8``).  Output is a list of YAML strings, one per manifest,
    separated by ``---`` document markers.
    """

    def __init__(self, namespace: str = "vpofa6-v8") -> None:
        self.namespace: str = namespace
        self.services: list[dict[str, Any]] = list(_SERVICE_CATALOG)

    # ── namespace ──────────────────────────────────────────────────────────
    def generate_namespace(self) -> str:
        return f"""\
apiVersion: v1
kind: Namespace
metadata:
  name: {self.namespace}
  labels:
    app.kubernetes.io/part-of: vpofa6-v8
    app.kubernetes.io/managed-by: kubectl
    pod-security.kubernetes.io/enforce: restricted
"""

    # ── configmaps ─────────────────────────────────────────────────────────
    def generate_configmaps(self) -> list[str]:
        return [
            f"""\
apiVersion: v1
kind: ConfigMap
metadata:
  name: vpofa6-config
  namespace: {self.namespace}
  labels:
    app.kubernetes.io/part-of: vpofa6-v8
data:
  VPOFA6_ENV: "production"
  VPOFA6_NAMESPACE: "{self.namespace}"
  PROMETHEUS_PORT: "9090"
  GRAFANA_PORT: "3000"
  JAEGER_UI_PORT: "16686"
  MLFLOW_TRACKING_URI: "http://mlflow.{self.namespace}.svc.cluster.local:5000"
  REDIS_URL: "redis://redis.{self.namespace}.svc.cluster.local:6379"
  POSTGRES_HOST: "postgres.{self.namespace}.svc.cluster.local"
  OTEL_EXPORTER_OTLP_ENDPOINT: "http://jaeger.{self.namespace}.svc.cluster.local:4318"
""",
            f"""\
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
  namespace: {self.namespace}
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    scrape_configs:
      - job_name: 'vpofa6'
        kubernetes_sd_configs:
          - role: pod
        relabel_configs:
          - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_scrape]
            action: keep
            regex: true
""",
        ]

    # ── secrets template ───────────────────────────────────────────────────
    def generate_secrets_template(self) -> str:
        return f"""\
# VPOFA6 V8 — Kubernetes Secrets template.
# Replace the Base64-encoded values with real secrets:
#   echo -n 'my-secret' | base64
# Apply with: kubectl apply -f secrets.yaml -n {self.namespace}
apiVersion: v1
kind: Secret
metadata:
  name: vpofa6-secrets
  namespace: {self.namespace}
type: Opaque
data:
  POSTGRES_PASSWORD: <base64-encoded-password>
  REDIS_PASSWORD: <base64-encoded-password>
  MINIO_ROOT_PASSWORD: <base64-encoded-password>
  GRAFANA_ADMIN_PASSWORD: <base64-encoded-password>
  BINANCE_API_KEY: <base64-encoded-key>
  BINANCE_API_SECRET: <base64-encoded-secret>
  IBKR_HOST: <base64-encoded-host>
  AWS_ACCESS_KEY_ID: <base64-encoded-key>
  AWS_SECRET_ACCESS_KEY: <base64-encoded-secret>
"""

    # ── deployments ────────────────────────────────────────────────────────
    def generate_deployments(self) -> list[str]:
        manifests: list[str] = []
        for svc in self.services:
            name = svc["name"]
            image = svc["image"]
            port = svc["port"]
            replicas = svc.get("replicas", 1)
            manifest = f"""\
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {name}
  namespace: {self.namespace}
  labels:
    app: {name}
    app.kubernetes.io/part-of: vpofa6-v8
spec:
  replicas: {replicas}
  selector:
    matchLabels:
      app: {name}
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        app: {name}
        app.kubernetes.io/part-of: vpofa6-v8
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "{port}"
    spec:
      securityContext:
        runAsNonRoot: true
        runAsUser: 1000
        fsGroup: 1000
      containers:
        - name: {name}
          image: {image}
          imagePullPolicy: Always
          ports:
            - containerPort: {port}
              name: http
          envFrom:
            - configMapRef:
                name: vpofa6-config
            - secretRef:
                name: vpofa6-secrets
          resources:
            requests:
              cpu: {svc['cpu_req']}
              memory: {svc['mem_req']}
            limits:
              cpu: {svc['cpu_lim']}
              memory: {svc['mem_lim']}
          readinessProbe:
            httpGet:
              path: /health
              port: {port}
            initialDelaySeconds: 15
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /health
              port: {port}
            initialDelaySeconds: 60
            periodSeconds: 30
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
"""
            if "pvc" in svc:
                manifest += f"""\
          volumeMounts:
            - name: data
              mountPath: /data
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: {name}-pvc
"""
            manifests.append(manifest)
        return manifests

    # ── services ───────────────────────────────────────────────────────────
    def generate_services(self) -> list[str]:
        manifests: list[str] = []
        for svc in self.services:
            name = svc["name"]
            port = svc["port"]
            svc_type = "ClusterIP"
            # External-facing services use LoadBalancer
            if name in {"vpofa6-api", "vpofa6-execution", "nginx"}:
                svc_type = "LoadBalancer"
            manifests.append(f"""\
apiVersion: v1
kind: Service
metadata:
  name: {name}
  namespace: {self.namespace}
  labels:
    app: {name}
    app.kubernetes.io/part-of: vpofa6-v8
spec:
  type: {svc_type}
  selector:
    app: {name}
  ports:
    - port: {port}
      targetPort: {port}
      protocol: TCP
      name: http
""")
        return manifests

    # ── HPAs ───────────────────────────────────────────────────────────────
    def generate_hpa(self) -> list[str]:
        manifests: list[str] = []
        for svc in self.services:
            if "hpa_max" not in svc:
                continue
            name = svc["name"]
            manifests.append(f"""\
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {name}-hpa
  namespace: {self.namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: {name}
  minReplicas: {svc['hpa_min']}
  maxReplicas: {svc['hpa_max']}
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: {svc['hpa_cpu']}
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
""")
        return manifests

    # ── ingress ────────────────────────────────────────────────────────────
    def generate_ingress(self) -> str:
        return f"""\
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: vpofa6-ingress
  namespace: {self.namespace}
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /$2
    nginx.ingress.kubernetes.io/rate-limit-requests: "100"
    nginx.ingress.kubernetes.io/rate-limit-window: "1m"
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  ingressClassName: nginx
  tls:
    - hosts: [vpofa6.example.com]
      secretName: vpofa6-tls
  rules:
    - host: vpofa6.example.com
      http:
        paths:
          - path: /api(/|$)(.*)
            pathType: ImplementationSpecific
            backend:
              service:
                name: vpofa6-api
                port: {{ number: 8000 }}
          - path: /mlflow(/|$)(.*)
            pathType: ImplementationSpecific
            backend:
              service:
                name: mlflow
                port: {{ number: 5000 }}
          - path: /grafana(/|$)(.*)
            pathType: ImplementationSpecific
            backend:
              service:
                name: grafana
                port: {{ number: 3000 }}
          - path: /prometheus(/|$)(.*)
            pathType: ImplementationSpecific
            backend:
              service:
                name: prometheus
                port: {{ number: 9090 }}
          - path: /jaeger(/|$)(.*)
            pathType: ImplementationSpecific
            backend:
              service:
                name: jaeger
                port: {{ number: 16686 }}
"""

    # ── network policies ───────────────────────────────────────────────────
    def generate_network_policies(self) -> list[str]:
        return [
            f"""\
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: default-deny-ingress
  namespace: {self.namespace}
spec:
  podSelector: {{}}
  policyTypes:
    - Ingress
""",
            f"""\
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: allow-same-namespace
  namespace: {self.namespace}
spec:
  podSelector: {{}}
  policyTypes:
    - Ingress
  ingress:
    - from:
        - podSelector: {{}}
""",
            f"""\
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: allow-nginx-to-api
  namespace: {self.namespace}
spec:
  podSelector:
    matchLabels:
      app: vpofa6-api
  policyTypes:
    - Ingress
  ingress:
    - from:
        - podSelector:
            matchLabels:
              app: nginx
      ports:
        - protocol: TCP
          port: 8000
""",
        ]

    # ── write all ──────────────────────────────────────────────────────────
    def write_all(self, out_dir: Path | str) -> list[Path]:
        """
        Write every manifest to ``out_dir/<category>/<name>.yaml``.

        Returns the list of paths written.
        """
        out = Path(out_dir)
        written: list[Path] = []
        sections: list[tuple[str, list[str] | str]] = [
            ("namespace", [self.generate_namespace()]),
            ("configmaps", self.generate_configmaps()),
            ("secrets", [self.generate_secrets_template()]),
            ("deployments", self.generate_deployments()),
            ("services", self.generate_services()),
            ("hpa", self.generate_hpa()),
            ("ingress", [self.generate_ingress()]),
            ("network-policies", self.generate_network_policies()),
        ]
        for category, items in sections:
            cat_dir = out / category
            cat_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(items, str):
                items = [items]
            for i, yaml_text in enumerate(items):
                # Best-effort filename: derive from kind/name in YAML.
                name = self._derive_filename(yaml_text, category, i)
                path = cat_dir / f"{name}.yaml"
                path.write_text(yaml_text, encoding="utf-8")
                written.append(path)
        logger.info("wrote %d K8s manifests to %s", len(written), out)
        return written

    @staticmethod
    def _derive_filename(yaml_text: str, category: str, idx: int) -> str:
        """Crude YAML parser for ``name:`` and ``kind:`` fields."""
        name: str | None = None
        for line in yaml_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("name: ") and name is None:
                name = stripped.split(":", 1)[1].strip()
                if name == "vpofa6-v8":
                    continue  # skip namespace name match
                break
        if name is None:
            name = f"{category}-{idx:02d}"
        # Sanitize for filesystem
        return name.replace("/", "-").replace(":", "-").replace("_", "-")


__all__ = ["K8sManifestBuilder"]
