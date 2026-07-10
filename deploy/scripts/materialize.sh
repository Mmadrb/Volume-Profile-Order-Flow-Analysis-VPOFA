#!/usr/bin/env bash
# VPOFA6 V8 — re-generate all deploy artifacts from the Python builders.
# Usage: ./deploy/scripts/materialize.sh
#
# Re-runs every DockerfileBuilder / DockerComposeBuilder / DashboardBuilder /
# AlertRulesBuilder / GitHubActionsGenerator and writes the output to disk.
# Use this after editing the builders.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"
python -m vpofa6_v8.mlops.materialize_deploy "${REPO_ROOT}"

# Generate GitHub Actions workflow
python -c "
from vpofa6_v8.mlops.cicd import GitHubActionsGenerator
gen = GitHubActionsGenerator()
gen.generate_workflow('${REPO_ROOT}')
print('✓ wrote .github/workflows/ci.yml')
"

# Generate K8s manifests (for future cloud migration)
python -c "
from vpofa6_v8.mlops.k8s import K8sManifestBuilder
builder = K8sManifestBuilder()
written = builder.write_all('${REPO_ROOT}/deploy/k8s')
print(f'✓ wrote {len(written)} K8s manifests to deploy/k8s/')
"

echo ""
echo "✓ All deploy artifacts materialized."
