"""Regression tests for package import ordering."""

from __future__ import annotations

import subprocess
import sys


def test_importing_rl_training_before_combat_has_no_circular_import():
    result = subprocess.run(
        [sys.executable, "-c", "import sts2_env.rl_training; print('ok')"],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
