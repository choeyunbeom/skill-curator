"""
Isolated skill execution. Runtime errors are caught, never crash the run (proposal).

GA skills have heterogeneous shapes (function name / arg name / return-vs-print all vary,
and some are broken), so we run each skill in a fresh subprocess via `_skill_runner.py`,
which imports the module, finds the entry function, calls it with the probe CSV as the
first positional arg, and prints a normalised, deterministic representation of the output.

`run()` returns that normalised string; on any failure (import error, SyntaxError,
missing column, timeout, ...) it raises, so the caller (dedup fingerprinting / health
monitor) can treat the skill as non-runnable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_RUNNER = Path(__file__).resolve().parent / "_skill_runner.py"
_BEGIN = "<<<SKILL_RESULT_BEGIN>>>"
_END = "<<<SKILL_RESULT_END>>>"


class SkillExecutionError(RuntimeError):
    """Raised when a skill cannot be executed or produces no parseable result."""


class Sandbox:
    def __init__(self, timeout: float = 30.0, float_decimals: int = 6,
                 python: str | None = None):
        self.timeout = timeout
        self.float_decimals = float_decimals
        # Use the GA venv interpreter by default (pandas/numpy are installed there).
        self.python = python or sys.executable

    def run(self, skill, probe, mode: str = "full") -> str:
        """Execute `skill` on `probe` and return the normalised output string.

        mode="full"    -> full normalised output (values + categorical labels + stdout).
        mode="numeric" -> only the numeric backbone (labels/text dropped), for bucketing
                          behaviourally-equivalent skills that word their labels differently.
        Raises SkillExecutionError on any failure. Deterministic: same skill + probe +
        float_decimals + mode => same string.
        """
        try:
            result = subprocess.run(
                [self.python, str(_RUNNER), str(skill.script_path),
                 str(probe.csv_path), str(self.float_decimals), mode],
                capture_output=True, text=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise SkillExecutionError(f"timeout after {self.timeout}s") from e

        if result.returncode != 0:
            raise SkillExecutionError(self._error_summary(result.stderr, result.stdout))
        return self._extract(result.stdout)

    @staticmethod
    def _error_summary(stderr: str, stdout: str) -> str:
        """Prefer the runner's concise 'SKILL_ERROR: <Type>: <msg>' line (the true cause)
        so callers like health_monitor can classify drift; fall back to trailing stderr."""
        for line in reversed((stderr or "").splitlines()):
            if line.startswith("SKILL_ERROR:"):
                return line[len("SKILL_ERROR:"):].strip()
        return (stderr or stdout or "non-zero exit").strip()[-500:]

    @staticmethod
    def _extract(stdout: str) -> str:
        if _BEGIN not in stdout or _END not in stdout:
            raise SkillExecutionError("no result sentinels in skill output")
        body = stdout.split(_BEGIN, 1)[1].split(_END, 1)[0]
        return body.strip("\n")
