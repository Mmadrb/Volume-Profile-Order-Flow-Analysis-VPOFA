"""
Materialize all V8 deploy artifacts to disk.

Run from the repo root:
    python -m vpofa6_v8.mlops.materialize_deploy
or:
    python deploy/scripts/materialize.py

Outputs:
    deploy/docker/docker-compose.yml
    deploy/docker/.env.example
    deploy/docker/nginx.conf
    deploy/docker/prometheus.yml
    deploy/docker/prometheus_alerts.yml
    deploy/docker/promtail.yml
    deploy/docker/grafana/provisioning/datasources/prometheus.yml
    deploy/docker/grafana/provisioning/dashboards/dashboards.yml
    deploy/docker/grafana/provisioning/dashboards/{trading,models,infrastructure,data,risk}.json
    deploy/docker/{base,api,worker,research,execution}.Dockerfile
    deploy/scripts/{install,start,stop,logs,backup,restore,healthcheck}.sh
    .github/workflows/ci.yml (optional)
"""
from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path

logger = logging.getLogger(__name__)


def main(repo_root: str = ".") -> None:
    root = Path(repo_root).resolve()
    deploy = root / "deploy"
    docker_dir = deploy / "docker"

    # 1. docker-compose.yml
    from vpofa6_v8.mlops.docker import DockerComposeBuilder
    DockerComposeBuilder().write(docker_dir / "docker-compose.yml")

    # 2. .env.example
    from vpofa6_v8.mlops.docker.compose_builder import _ENV_TEMPLATE
    (docker_dir / ".env.example").write_text(_ENV_TEMPLATE, encoding="utf-8")

    # 3. Dockerfiles
    from vpofa6_v8.mlops.docker import DockerfileBuilder
    DockerfileBuilder().write_all(root)

    # 4. Prometheus alerts
    from vpofa6_v8.mlops.monitoring import AlertRulesBuilder
    AlertRulesBuilder().write(docker_dir / "prometheus_alerts.yml")

    # 5. Grafana dashboards + datasource + provider
    from vpofa6_v8.mlops.monitoring import DashboardBuilder
    db = DashboardBuilder()
    dash_dir = docker_dir / "grafana" / "provisioning" / "dashboards"
    dash_dir.mkdir(parents=True, exist_ok=True)
    for name, dashboard in db.build_all().items():
        (dash_dir / f"{name}.json").write_text(
            json.dumps(dashboard, indent=2, default=str), encoding="utf-8"
        )

    # dashboards provider YAML
    (dash_dir / "dashboards.yml").write_text(
        """apiVersion: 1

providers:
  - name: 'VPOFA6 V8 Dashboards'
    orgId: 1
    folder: 'VPOFA6 V8'
    type: file
    disableDeletion: false
    updateIntervalSeconds: 30
    allowUiUpdates: true
    options:
      path: /etc/grafana/provisioning/dashboards
""", encoding="utf-8")

    # datasource provisioning
    ds_dir = docker_dir / "grafana" / "provisioning" / "datasources"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "prometheus.yml").write_text(
        """apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    uid: prometheus
    url: http://prometheus:9090
    isDefault: true
    editable: true
    jsonData:
      timeInterval: '15s'

  - name: Loki
    type: loki
    access: proxy
    uid: loki
    url: http://loki:3100
    jsonData:
      maxLines: 1000

  - name: Jaeger
    type: jaeger
    access: proxy
    uid: jaeger
    url: http://jaeger:16686
""", encoding="utf-8")

    print(f"✓ Materialized deploy artifacts to {deploy}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(os.environ.get("VPOFA6_REPO_ROOT", "."))
