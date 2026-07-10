"""
V8 CI/CD subsystem.

Public API:
    CIPipeline            — runs lint/test/security/build/push/deploy.
    CIRunResult           — single-step outcome dataclass.
    GitHubActionsGenerator — generates .github/workflows/ci.yml.
"""
from __future__ import annotations

from vpofa6_v8.mlops.cicd.github_actions import (
    CIGitHubActions,
    GitHubActionsGenerator,
)
from vpofa6_v8.mlops.cicd.pipeline import CIPipeline, CIRunResult

__all__ = [
    "CIGitHubActions",
    "CIPipeline",
    "CIRunResult",
    "GitHubActionsGenerator",
]
