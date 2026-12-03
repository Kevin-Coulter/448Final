"""Tiny worker intended to run inside the isolated container only."""

from __future__ import annotations

import contextlib
import builtins
import io
import json
import sys
import traceback
from pathlib import Path

import pandas as pd


class _BoundedText(io.TextIOBase):
    def __init__(self, limit: int = 12_000) -> None:
        self.parts: list[str] = []
        self.length = 0
        self.limit = limit
        self.truncated = False

    def write(self, text: str) -> int:
        remaining = self.limit - self.length
        if remaining > 0:
            self.parts.append(text[:remaining])
            self.length += min(len(text), remaining)
        if len(text) > max(remaining, 0):
            self.truncated = True
        return len(text)

    def getvalue(self) -> str:
        return "".join(self.parts)


def main() -> int:
    request = json.load(io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8"))
    stdout = _BoundedText()
    stderr = _BoundedText()
    status = "success"
    errors = None
    try:
        raw = pd.read_csv("/workspace/data/flights.csv", keep_default_na=True)
        if "rownames" not in raw.columns:
            raise ValueError("CSV has no rownames export column")
        df = raw.drop(columns=["rownames"])
        safe_builtins = {name: getattr(builtins, name) for name in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "print", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip")}
        namespace = {"pd": pd, "json": json, "df": df, "__builtins__": safe_builtins}
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(compile(Path("/workspace/code.py").read_text(encoding="utf-8"), "<generated>", "exec"), namespace, namespace)
        if stdout.truncated or stderr.truncated:
            status = "output_limit"
            errors = "stdout or stderr exceeded the configured output limit"
    except Exception:
        status = "error"
        errors = traceback.format_exc(limit=8)[-12_000:]
    print(json.dumps({"status": status, "stdout": stdout.getvalue(), "stderr": stderr.getvalue(), "errors": errors}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

