"""
Sandboxed executor for LLM-generated code (E5 solver loop).

The DABench solver asks the LLM to write pandas code, runs it here, and feeds the stdout
back so the LLM can read the real numbers instead of hallucinating them (DABench is a
code-interpreter benchmark). This is separate from `sandbox._skill_runner`, which runs
*library skills* (an entry-function convention); here the code is arbitrary and just
prints its results.

Isolation + safety (proposal: sandbox errors are caught, never crash the run):
  - runs in a fresh subprocess with a timeout;
  - captures stdout/stderr; any exception is returned as text, not raised;
  - the working directory is a scratch dir so stray file writes don't touch the repo.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str | None:
    """Return the last ```python fenced block in `text` (the LLM's final code), or None."""
    blocks = _FENCE.findall(text or "")
    if not blocks:
        return None
    # Prefer the last block that actually looks like runnable code (has pandas/print/=).
    for block in reversed(blocks):
        if any(tok in block for tok in ("pd.", "print(", "import", "=")):
            return block.strip()
    return blocks[-1].strip()


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str

    def as_feedback(self, max_chars: int = 2000) -> str:
        if self.ok:
            out = self.stdout.strip() or "(no output)"
            return out[:max_chars]
        err = (self.stderr.strip() or "unknown error")
        return f"ERROR:\n{err[:max_chars]}"


def run_code(code: str, timeout: float = 30.0, python: str | None = None) -> ExecResult:
    """Execute `code` in a subprocess, capturing output. Never raises for code errors."""
    python = python or sys.executable
    with tempfile.TemporaryDirectory(prefix="e5_exec_") as tmp:
        script = Path(tmp) / "solve.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [python, str(script)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(ok=False, stdout="", stderr=f"timeout after {timeout}s")
        return ExecResult(ok=proc.returncode == 0, stdout=proc.stdout, stderr=proc.stderr)
