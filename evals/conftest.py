"""Pytest configuration registering the optional `--run-llm-evals` flag."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add CLI flag guarding paid/live DeepEval LLM-as-a-Judge tests."""
    parser.addoption(
        "--run-llm-evals",
        action="store_true",
        default=False,
        help="Run live LLM-as-a-Judge DeepEval metrics (requires API credentials).",
    )
