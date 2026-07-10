"""
V8 CI/CD pipeline runner.

Wraps common dev-ops commands (ruff, black, mypy, pytest, pip-audit,
bandit, docker build / push / deploy) behind a uniform
:class:`CIRunResult` interface so the same code can run locally, in
GitHub Actions, or in any CI backend.

Each command runs via :mod:`subprocess` with a hard timeout, captures
stdout + stderr, and reports structured failures.  Heavy dependencies
(ruff, mypy, bandit, docker CLI) are invoked as subprocesses — never
imported — so this module has zero hard third-party requirements.
"""
from __future__ import annotations

import logging
import os
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class CIRunResult:
    """Outcome of a single CI step."""

    step: str
    success: bool
    output: str = ""
    duration_seconds: float = 0.0
    failures: list[str] = field(default_factory=list)
    command: str = ""
    exit_code: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "success": self.success,
            "duration_seconds": self.duration_seconds,
            "failures": self.failures,
            "exit_code": self.exit_code,
            "command": self.command,
            "output_truncated": self.output[:4096],
        }

    def __bool__(self) -> bool:
        return self.success


def _run(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: int = 600,
    env: Optional[dict[str, str]] = None,
) -> CIRunResult:
    """Run a subprocess command, returning a :class:`CIRunResult`."""
    start = time.perf_counter()
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    logger.info("CI step running: %s (cwd=%s)", cmd_str, cwd)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )
        duration = time.perf_counter() - start
        output = (proc.stdout or "") + (proc.stderr or "")
        success = proc.returncode == 0
        failures: list[str] = []
        if not success:
            failures = [
                f"exit code {proc.returncode}",
                *(proc.stderr or "").splitlines()[:20],
            ]
        return CIRunResult(
            step=cmd[0] if cmd else "unknown",
            success=success,
            output=output,
            duration_seconds=duration,
            failures=failures,
            command=cmd_str,
            exit_code=proc.returncode,
        )
    except FileNotFoundError as exc:
        return CIRunResult(
            step=cmd[0] if cmd else "unknown",
            success=False,
            output=str(exc),
            duration_seconds=time.perf_counter() - start,
            failures=[f"command not found: {cmd[0]}"],
            command=cmd_str,
        )
    except subprocess.TimeoutExpired as exc:
        return CIRunResult(
            step=cmd[0] if cmd else "unknown",
            success=False,
            output=exc.stdout or "",
            duration_seconds=float(exc.timeout),
            failures=[f"timeout after {exc.timeout}s"],
            command=cmd_str,
        )


class CIPipeline:
    """
    V8 CI/CD pipeline runner.

    Parameters
    ----------
    repo_path
        Root of the V8 repo (contains ``pyproject.toml``).
    container_registry
        Registry URL for ``push_image`` (default from :class:`MLOpsConfig`).
    python_executable
        Python binary used to invoke tools.  Defaults to ``sys.executable``.
    """

    def __init__(
        self,
        repo_path: Path | str,
        container_registry: str = "ghcr.io/vpofa6",
        python_executable: Optional[str] = None,
    ) -> None:
        self.repo_path: Path = Path(repo_path)
        self.container_registry: str = container_registry
        import sys
        self.python: str = python_executable or sys.executable

    # ── linting ────────────────────────────────────────────────────────────
    def run_linting(self, repo_path: Optional[Path | str] = None) -> CIRunResult:
        """
        Run ruff + black --check + mypy.

        Each tool's output is concatenated; the result is success only if
        *all* tools pass.
        """
        cwd = Path(repo_path) if repo_path else self.repo_path
        results: list[CIRunResult] = []
        for cmd in (
            [self.python, "-m", "ruff", "check", "."],
            [self.python, "-m", "black", "--check", "."],
            [self.python, "-m", "mypy", "vpofa6_v8"],
        ):
            results.append(_run(cmd, cwd=cwd, timeout=300))
        success = all(r.success for r in results)
        output = "\n\n".join(f"=== {r.command} ===\n{r.output}" for r in results)
        failures: list[str] = []
        for r in results:
            if not r.success:
                failures.extend(r.failures)
        return CIRunResult(
            step="linting",
            success=success,
            output=output,
            duration_seconds=sum(r.duration_seconds for r in results),
            failures=failures,
            command="ruff + black + mypy",
        )

    # ── tests ──────────────────────────────────────────────────────────────
    def run_tests(self, repo_path: Optional[Path | str] = None) -> CIRunResult:
        """Run pytest with coverage."""
        cwd = Path(repo_path) if repo_path else self.repo_path
        cmd = [
            self.python, "-m", "pytest",
            "--cov=vpofa6_v8",
            "--cov-report=term-missing",
            "--cov-report=xml:coverage.xml",
            "--junitxml=pytest.xml",
            "-v",
        ]
        return _run(cmd, cwd=cwd, timeout=1800)

    # ── security ───────────────────────────────────────────────────────────
    def run_security_scan(self, repo_path: Optional[Path | str] = None) -> CIRunResult:
        """Run pip-audit + bandit + a secret scan."""
        cwd = Path(repo_path) if repo_path else self.repo_path
        results: list[CIRunResult] = [
            _run([self.python, "-m", "pip_audit"], cwd=cwd, timeout=300),
            _run([self.python, "-m", "bandit", "-r", "vpofa6_v8", "-q"], cwd=cwd, timeout=300),
        ]
        # Simple secret scan: ripgrep for common patterns
        try:
            results.append(_run(
                ["rg", "--color=never", "-n",
                 r"(api[_-]?key|secret|password|token)\s*=\s*['\"][A-Za-z0-9]{8,}",
                 "-g", "!.env.example",
                 "-g", "!*.md",
                 "."],
                cwd=cwd, timeout=120,
            ))
            # rg returns non-zero if no matches — that's the desired case
            last = results[-1]
            if last.exit_code == 1 and "no matches" in (last.output or "").lower():
                results[-1] = CIRunResult(
                    step="secret_scan",
                    success=True,
                    output="no secrets found",
                    duration_seconds=last.duration_seconds,
                    command=last.command,
                )
        except FileNotFoundError:
            # rg not installed — skip
            pass

        success = all(r.success for r in results)
        output = "\n\n".join(f"=== {r.command} ===\n{r.output}" for r in results)
        failures: list[str] = []
        for r in results:
            if not r.success:
                failures.extend(r.failures)
        return CIRunResult(
            step="security_scan",
            success=success,
            output=output,
            duration_seconds=sum(r.duration_seconds for r in results),
            failures=failures,
            command="pip-audit + bandit + secret scan",
        )

    # ── docker build / push / deploy ───────────────────────────────────────
    def build_docker_image(
        self,
        repo_path: Optional[Path | str] = None,
        tag: str = "latest",
        dockerfile: str = "Dockerfile",
    ) -> CIRunResult:
        """Build the Docker image for the given tag."""
        cwd = Path(repo_path) if repo_path else self.repo_path
        full_tag = f"{self.container_registry}/vpofa6-v8:{tag}"
        cmd = ["docker", "build", "-t", full_tag, "-f", dockerfile, "."]
        result = _run(cmd, cwd=cwd, timeout=1800)
        result.step = "build_docker_image"
        return result

    def push_image(self, tag: str = "latest") -> CIRunResult:
        """Push the tagged image to the configured registry."""
        full_tag = f"{self.container_registry}/vpofa6-v8:{tag}"
        return _run(["docker", "push", full_tag], cwd=self.repo_path, timeout=1800)

    def deploy(
        self,
        tag: str = "latest",
        environment: str = "staging",
    ) -> CIRunResult:
        """
        Deploy via Docker Compose (single-host) with the requested tag.

        The ``VPOFA6_IMAGE_TAG`` environment variable is set so the
        compose file's ``${VPOFA6_IMAGE_TAG:-latest}`` interpolation
        picks up the new tag.
        """
        env = {"VPOFA6_IMAGE_TAG": tag, "VPOFA6_ENV": environment}
        cwd = self.repo_path / "deploy" / "docker"
        # Pull + up -d
        result = _run(
            ["docker", "compose", "pull"],
            cwd=cwd, timeout=600, env=env,
        )
        if not result.success:
            result.step = "deploy_pull"
            return result
        up_result = _run(
            ["docker", "compose", "up", "-d", "--remove-orphans"],
            cwd=cwd, timeout=600, env=env,
        )
        up_result.step = "deploy"
        return up_result

    # ── full pipeline ──────────────────────────────────────────────────────
    def run_full_pipeline(
        self,
        tag: str = "latest",
        environment: str = "staging",
        skip_security: bool = False,
        skip_docker: bool = False,
    ) -> dict[str, CIRunResult]:
        """
        Run lint → test → (security) → (build → push → deploy).

        Returns a dict of step name → :class:`CIRunResult`.  Stops after
        the first failure (gated pipeline).
        """
        results: dict[str, CIRunResult] = {}
        results["linting"] = self.run_linting()
        if not results["linting"]:
            logger.warning("pipeline aborted: linting failed")
            return results
        results["tests"] = self.run_tests()
        if not results["tests"]:
            logger.warning("pipeline aborted: tests failed")
            return results
        if not skip_security:
            results["security"] = self.run_security_scan()
            if not results["security"]:
                logger.warning("pipeline aborted: security scan failed")
                return results
        if not skip_docker:
            results["build"] = self.build_docker_image(tag=tag)
            if not results["build"]:
                logger.warning("pipeline aborted: docker build failed")
                return results
            results["push"] = self.push_image(tag=tag)
            if not results["push"]:
                logger.warning("pipeline aborted: docker push failed")
                return results
            results["deploy"] = self.deploy(tag=tag, environment=environment)
        return results


__all__ = ["CIPipeline", "CIRunResult"]
