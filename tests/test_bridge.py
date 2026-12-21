"""Unit tests for the MiRustAssistant -> MiRust compiler bridge."""

from app.compiler_bridge import check_code, get_knowledge_paths, run_code


def test_knowledge_paths_exist():
    paths = get_knowledge_paths()
    for name, path in paths.items():
        assert path.exists(), f"Missing MiRust knowledge source '{name}': {path}"


def test_check_code_valid():
    res = check_code("fn main() { println_i32(42); }")
    assert res["ok"] is True
    assert res["stage"] == "ok"
    assert res["error"] is None


def test_check_code_static_error():
    res = check_code('fn main() { let x: i32 = "hello"; }')
    assert res["ok"] is False
    assert res["stage"] == "checker"
    assert res["error"]


def test_run_code_valid():
    res = run_code('fn main() { println_string("bridge ok"); }')
    assert res["ok"] is True
    assert res["stdout"].strip() == "bridge ok"


def test_run_code_timeout():
    res = run_code("fn main() { while (true) {} }", timeout=0.5)
    assert res["ok"] is False
    assert res["stage"] == "timeout"
