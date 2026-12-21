"""
Bridge between MiRustAssistant and the MiRust Compiler Engine repository.

Dynamically loads `check_mirust` and `run_mirust` from `MIRUST_PATH/src/compiler.py`
and exposes helper paths to MiRust's official knowledge sources (spec, grammar,
runtime IO, static errors, examples, and codegen tests).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Dict, Optional

from app.config import settings


_COMPILER_MODULE: Optional[ModuleType] = None


def get_mirust_root(mirust_path: Optional[Path] = None) -> Path:
    root = (mirust_path or settings.mirust_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"MiRust repository not found at '{root}'. "
            "Clone https://github.com/pnxloi/MiRust next to MiRustAssistant "
            "or set MIRUST_PATH in .env."
        )
    return root


def get_knowledge_paths(mirust_path: Optional[Path] = None) -> Dict[str, Path]:
    """Return paths to official MiRust knowledge base source files."""
    root = get_mirust_root(mirust_path)
    return {
        "spec_pdf": root / "specification" / "language_spec_v1.0.pdf",
        "grammar": root / "src" / "grammar" / "MiRust.g4",
        "runtime_io": root / "src" / "runtime" / "io.java",
        "static_errors": root / "src" / "checker" / "StaticError.py",
        "examples_dir": root / "examples",
        "codegen_tests": root / "test" / "test-codegen.py",
    }


def _load_compiler_module(mirust_path: Optional[Path] = None) -> ModuleType:
    global _COMPILER_MODULE
    if _COMPILER_MODULE is not None and mirust_path is None:
        return _COMPILER_MODULE

    root = get_mirust_root(mirust_path)
    src_dir = root / "src"
    compiler_file = src_dir / "compiler.py"
    if not compiler_file.is_file():
        raise FileNotFoundError(f"MiRust compiler API not found at '{compiler_file}'.")

    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    spec = importlib.util.spec_from_file_location("mirust_compiler_engine", compiler_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load compiler module from '{compiler_file}'.")

    module = importlib.util.module_from_spec(spec)
    sys.modules["mirust_compiler_engine"] = module
    spec.loader.exec_module(module)

    if mirust_path is None:
        _COMPILER_MODULE = module
    return module


def check_code(code: str, mirust_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run MiRust lexical, syntax, and static semantic checks on `code`."""
    compiler = _load_compiler_module(mirust_path)
    return compiler.check_mirust(code).to_dict()


def run_code(
    code: str,
    timeout: Optional[float] = None,
    mirust_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check, compile to JVM bytecode, and execute MiRust `code`."""
    compiler = _load_compiler_module(mirust_path)
    effective_timeout = settings.compiler_timeout if timeout is None else timeout
    return compiler.run_mirust(code, timeout=effective_timeout).to_dict()
