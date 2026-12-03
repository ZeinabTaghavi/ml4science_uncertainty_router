"""Code-quality guard for the P1 modules: every public class and function has a docstring."""
import ast
import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1_FILES = sorted({*glob.glob(str(ROOT / "methods" / "*p1*.py")), *glob.glob(str(ROOT / "experiments" / "p1_*.py"))})


def _missing(path):
    tree = ast.parse(Path(path).read_text())
    return [n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")
            and ast.get_docstring(n) is None]


def test_every_public_p1_definition_has_a_docstring():
    missing = {Path(f).name: m for f in P1_FILES if (m := _missing(f))}
    assert not missing, f"public P1 definitions without a docstring: {missing}"


def test_p1_modules_have_a_module_docstring():
    assert all(ast.get_docstring(ast.parse(Path(f).read_text())) for f in P1_FILES)
