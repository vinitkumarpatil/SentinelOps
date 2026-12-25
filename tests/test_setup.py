"""Sanity checks verifying the SentinelOps monorepo setup and Python environment."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import fastapi
import pydantic
import pydantic_settings

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS: tuple[str, ...] = (
    "backend/ml",
    "backend/rag",
    "backend/mcp_servers",
    "backend/agents",
    "backend/api",
    "evals",
    "frontend",
    "data/runbooks",
    "tests",
)

REQUIRED_FILES: tuple[str, ...] = (
    "GEMINI.md",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
    "Makefile",
)

BACKEND_PACKAGES: tuple[str, ...] = (
    "backend",
    "backend.ml",
    "backend.rag",
    "backend.mcp_servers",
    "backend.agents",
    "backend.api",
    "evals",
)


def test_python_version_is_3_11_or_newer() -> None:
    """Ensure the runtime meets the Python 3.11+ requirement."""
    assert sys.version_info >= (3, 11), (
        f"SentinelOps requires Python 3.11+, got {sys.version_info.major}.{sys.version_info.minor}"
    )


def test_required_directories_exist() -> None:
    """Verify the monorepo directory structure is present."""
    missing = [rel for rel in REQUIRED_DIRS if not (REPO_ROOT / rel).is_dir()]
    assert not missing, f"Missing required directories: {missing}"


def test_required_root_files_exist() -> None:
    """Verify core project configuration and engineering rules files exist."""
    missing = [rel for rel in REQUIRED_FILES if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Missing required root files: {missing}"


def test_core_dependencies_importable() -> None:
    """Verify Pydantic v2, pydantic-settings, and FastAPI are installed."""
    assert pydantic.__version__.startswith("2."), (
        f"Expected Pydantic v2, got {pydantic.__version__}"
    )
    assert fastapi.__version__
    assert pydantic_settings.__version__


def test_packages_importable() -> None:
    """Verify all backend and evaluation packages can be imported."""
    for pkg in BACKEND_PACKAGES:
        module = importlib.import_module(pkg)
        assert module is not None
