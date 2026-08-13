"""
Out-of-process skill runner (invoked by sandbox.Sandbox as a subprocess).

GA skills have heterogeneous shapes (observed in the collected corpus):
  - a function taking the CSV path as its first positional arg, but the arg NAME varies
    (file_path / csv_path / filepath);
  - the function usually RETURNS a value and its `__main__` example is commented out, so
    a plain `python skill.py` prints nothing;
  - some "skills" are broken (markdown saved as .py, or a SyntaxError from a literal
    newline in a print string).

This runner is executed in a fresh subprocess for isolation. It:
  1. imports the skill module (may fail -> exit non-zero);
  2. finds the target function (heuristics below);
  3. calls it with the probe CSV as the first positional arg (extra params ignored unless
     the signature clearly wants them);
  4. captures both the return value and anything printed, and emits a NORMALISED,
     deterministic representation to stdout wrapped in sentinels.

Usage: python _skill_runner.py <skill_path> <csv_path> [float_decimals]
Output on success: RESULT_BEGIN\n<normalised>\nRESULT_END
Any failure -> non-zero exit, traceback on stderr (sandbox turns this into an exception).
"""
from __future__ import annotations

import importlib.util
import inspect
import io
import sys
from contextlib import redirect_stdout

RESULT_BEGIN = "<<<SKILL_RESULT_BEGIN>>>"
RESULT_END = "<<<SKILL_RESULT_END>>>"


def _load_module(skill_path: str):
    spec = importlib.util.spec_from_file_location("skill_under_test", skill_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load spec for {skill_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # raises on SyntaxError / import errors / markdown-as-py
    return mod


def _pick_function(mod):
    """Choose the skill's entry function.

    Prefer a module-level function defined in this file (not imported), taking >=1
    positional parameter. If several, prefer the one whose first param name hints at a
    path/file, else the first defined."""
    candidates = []
    for name, obj in vars(mod).items():
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
            params = [p for p in inspect.signature(obj).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            if params:
                candidates.append((name, obj, params))
    if not candidates:
        raise ValueError("no suitable module-level function with a positional parameter")

    def score(item):
        _, _, params = item
        first = params[0].name.lower()
        return 0 if any(k in first for k in ("path", "file", "csv")) else 1

    candidates.sort(key=score)
    return candidates[0][1]


def _normalise(value, printed: str, decimals: int, mode: str = "full") -> str:
    """Deterministic string form of the skill's observable output.

    - round floats (incl. those inside pandas/numpy/containers) to `decimals`;
    - stable ordering for dict/Series so key order doesn't change the fingerprint;
    - include captured stdout (stripped) so print-style skills are comparable too.
    """
    import numbers

    def norm(v):
        # pandas / numpy without importing them unless present
        tname = type(v).__module__
        if tname.startswith("pandas"):
            try:
                import pandas as pd
                if isinstance(v, pd.Series):
                    return {str(k): norm(x) for k, x in sorted(v.to_dict().items(), key=lambda kv: str(kv[0]))}
                if isinstance(v, pd.DataFrame):
                    return norm(v.to_dict("records"))
            except Exception:
                return repr(v)
        if tname.startswith("numpy"):
            try:
                return norm(v.item()) if hasattr(v, "item") else repr(v)
            except Exception:
                return repr(v)
        if isinstance(v, bool):
            return v
        if isinstance(v, numbers.Real) and not isinstance(v, numbers.Integral):
            return round(float(v), decimals)
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v

    normed = norm(value)
    if mode == "numeric":
        # Keep only the numeric backbone of the output, in traversal order. Categorical
        # labels (which equivalent skills often word differently, e.g. "strong linear
        # relationship" vs "Strong positive correlation") are dropped for bucketing; the
        # full-mode fingerprint still records them as merge evidence.
        return repr(_numbers_only(normed))

    parts = [repr(normed)]
    p = printed.strip()
    if p:
        parts.append("STDOUT:" + p)
    return "\n".join(parts)


def _numbers_only(v):
    """Flatten the normalised value to just its real numbers, in a stable order."""
    import numbers
    out = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, numbers.Real):
            out.append(round(float(x), 12))
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for e in x:
                walk(e)

    walk(v)
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: _skill_runner.py <skill> <csv> [decimals] [mode]", file=sys.stderr)
        return 2
    skill_path, csv_path = sys.argv[1], sys.argv[2]
    decimals = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    mode = sys.argv[4] if len(sys.argv) > 4 else "full"

    try:
        mod = _load_module(skill_path)
        fn = _pick_function(mod)
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = fn(csv_path)  # CSV path as first positional arg
        out = _normalise(result, buf.getvalue(), decimals, mode)
    except BaseException as e:  # noqa: BLE001 — report the true cause concisely
        # Emit a single-line "ErrorType: message" as the LAST stderr line so the health
        # monitor can classify schema/dependency drift (KeyError, ModuleNotFoundError,
        # SyntaxError, AttributeError, ...). The full traceback still precedes it.
        import traceback
        traceback.print_exc()
        print(f"SKILL_ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(RESULT_BEGIN + "\n" + out + "\n" + RESULT_END + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
