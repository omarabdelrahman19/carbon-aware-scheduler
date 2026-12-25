"""Static AST and repository security guardrail tests."""

import ast
import json
import re
from pathlib import Path
from typing import Iterator

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_CORE_DIR = PROJECT_ROOT / "research_core"
MODELS_DIR = PROJECT_ROOT / "models_artifacts"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

ALLOWED_URL_PREFIX = "https://api.carbonintensity.org.uk/"

FORBIDDEN_IMPORT_MODULES = frozenset(
    {
        "pickle",
        "_pickle",
        "cPickle",
        "joblib",
        "marshal",
        "shelve",
        "subprocess",
        "importlib",
    }
)

FORBIDDEN_DIRECT_CALLS = frozenset({"eval", "exec", "compile", "__import__"})

FORBIDDEN_ATTR_CALLS = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("yaml", "load"),
        ("importlib", "import_module"),
        ("builtins", "eval"),
        ("builtins", "exec"),
        ("builtins", "compile"),
        ("builtins", "__import__"),
    }
)

FORBIDDEN_FROM_IMPORT_SYMBOLS = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("yaml", "load"),
        ("builtins", "eval"),
        ("builtins", "exec"),
        ("builtins", "compile"),
        ("builtins", "__import__"),
    }
)

FORBIDDEN_SERIALIZED_SUFFIXES = frozenset({".pkl", ".pickle", ".joblib", ".sav"})
SKIP_WALK_DIRS = frozenset({".venv", "node_modules", ".git", "__pycache__", ".pytest_cache"})

URL_REGEX = re.compile(r"""https?://[^\s"'<>]+""")

ALLOWED_FRONTEND_NAMESPACE_URLS = frozenset({"http://www.w3.org/2000/svg"})

FRONTEND_FORBIDDEN_PATTERNS = (
    ("dangerouslySetInnerHTML", re.compile(r"\bdangerouslySetInnerHTML\b")),
    ("innerHTML", re.compile(r"\binnerHTML\b")),
    ("outerHTML", re.compile(r"\bouterHTML\b")),
    ("insertAdjacentHTML", re.compile(r"\binsertAdjacentHTML\b")),
    ("document.write", re.compile(r"\bdocument\.write\b")),
    ("setAttribute style", re.compile(r"""setAttribute\s*\(\s*['"]style['"]""")),
    ("inline .style mutation", re.compile(r"\.style\b")),
    ("Function(", re.compile(r"\bFunction\s*\(")),
    ("new Function", re.compile(r"\bnew\s+Function\b")),
    ("eval(", re.compile(r"\beval\s*\(")),
)


def _iter_python_files(directory: Path) -> Iterator[Path]:
    """Yield all Python files under directory, sorted deterministically."""
    if not directory.exists():
        return
    for path in sorted(directory.rglob("*.py")):
        if not any(part in SKIP_WALK_DIRS for part in path.parts):
            yield path


def _parse_ast(path: Path) -> ast.AST:
    """Parse a Python source file into an AST."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _resolve_dotted_name(node: ast.AST) -> tuple[str, ...] | None:
    """Resolve an attribute/name chain such as os.system into ('os', 'system')."""
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        parent = _resolve_dotted_name(node.value)
        if parent is not None:
            return (*parent, node.attr)
    return None


def test_no_forbidden_imports_in_research_core() -> None:
    """Fail if any module in research_core imports forbidden libraries."""
    py_files = list(_iter_python_files(RESEARCH_CORE_DIR))
    assert py_files, "Expected Python files in research_core/"

    violations: list[str] = []
    for path in py_files:
        tree = _parse_ast(path)
        rel = path.relative_to(PROJECT_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORT_MODULES:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden import '{alias.name}'"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORT_MODULES:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden from-import '{node.module}'"
                        )
                    for alias in node.names:
                        if (root_mod, alias.name) in FORBIDDEN_FROM_IMPORT_SYMBOLS:
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden symbol '{root_mod}.{alias.name}'"
                            )

    assert not violations, "Forbidden imports detected:\n" + "\n".join(violations)


def test_no_forbidden_calls_in_research_core() -> None:
    """Fail if any module in research_core invokes forbidden primitives."""
    py_files = list(_iter_python_files(RESEARCH_CORE_DIR))
    assert py_files, "Expected Python files in research_core/"

    violations: list[str] = []
    for path in py_files:
        tree = _parse_ast(path)
        rel = path.relative_to(PROJECT_ROOT)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in FORBIDDEN_DIRECT_CALLS:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden call '{func.id}()'"
                    )
            elif isinstance(func, ast.Attribute):
                parts = _resolve_dotted_name(func)
                if parts is None:
                    continue
                if parts[0] in FORBIDDEN_IMPORT_MODULES:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden module call '{'.'.join(parts)}()'"
                    )
                elif len(parts) >= 2 and (parts[0], parts[1]) in FORBIDDEN_ATTR_CALLS:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden call '{'.'.join(parts)}()'"
                    )

    assert not violations, "Forbidden calls detected:\n" + "\n".join(violations)


def test_only_allowlisted_urls_in_research_core() -> None:
    """Fail if any string literal URL in research_core is outside the allowlist."""
    py_files = list(_iter_python_files(RESEARCH_CORE_DIR))
    assert py_files, "Expected Python files in research_core/"

    violations: list[str] = []
    for path in py_files:
        tree = _parse_ast(path)
        rel = path.relative_to(PROJECT_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for match in URL_REGEX.findall(node.value):
                    if not match.startswith(ALLOWED_URL_PREFIX):
                        violations.append(
                            f"{rel}:{node.lineno}: non-allowlisted URL '{match}'"
                        )

    assert not violations, "Non-allowlisted URLs detected:\n" + "\n".join(violations)


def test_no_forbidden_serialized_files() -> None:
    """Fail if forbidden binary model/pickle files exist or models aren't .txt/.json."""
    violations: list[str] = []

    def _walk_workspace(directory: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.name in SKIP_WALK_DIRS:
                continue
            if entry.is_dir():
                _walk_workspace(entry)
            elif entry.is_file():
                if entry.suffix.lower() in FORBIDDEN_SERIALIZED_SUFFIXES:
                    violations.append(
                        f"Forbidden serialized file: {entry.relative_to(PROJECT_ROOT)}"
                    )

    _walk_workspace(PROJECT_ROOT)

    if MODELS_DIR.exists():
        for artifact in sorted(MODELS_DIR.rglob("*")):
            if artifact.is_file() and artifact.suffix.lower() not in {".txt", ".json"}:
                violations.append(
                    f"Non-text/json artifact in models_artifacts/: {artifact.relative_to(PROJECT_ROOT)}"
                )

    assert not violations, "Forbidden artifacts detected:\n" + "\n".join(violations)


def test_frontend_guardrails_when_present() -> None:
    """Enforce zero XSS sinks, zero external URLs, and strict CSP across dashboard/."""
    index_html = DASHBOARD_DIR / "index.html"
    if not index_html.exists():
        pytest.skip("dashboard/index.html not created yet")

    violations: list[str] = []
    files_to_scan: list[Path] = []
    for ext in ("*.html", "*.js", "*.css"):
        files_to_scan.extend(sorted(DASHBOARD_DIR.rglob(ext)))

    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        rel = path.relative_to(PROJECT_ROOT)
        for label, pattern in FRONTEND_FORBIDDEN_PATTERNS:
            if pattern.search(content):
                violations.append(f"{rel}: forbidden pattern '{label}'")
        for url in URL_REGEX.findall(content):
            if url not in ALLOWED_FRONTEND_NAMESPACE_URLS:
                violations.append(f"{rel}: external URL forbidden in frontend '{url}'")

    html_text = index_html.read_text(encoding="utf-8")
    if re.search(r"""\bstyle\s*=""", html_text):
        violations.append("dashboard/index.html: inline style= attribute forbidden under strict CSP")

    for required_directive in (
        "default-src 'self'",
        "connect-src 'none'",
        "script-src 'self'",
        "object-src 'none'",
        "style-src 'self'",
    ):
        if required_directive not in html_text:
            violations.append(
                f"Missing strict CSP directive '{required_directive}' in dashboard/index.html"
            )

    for forbidden_csp in ("'unsafe-inline'", "'unsafe-eval'"):
        if forbidden_csp in html_text:
            violations.append(
                f"Forbidden CSP keyword {forbidden_csp} in dashboard/index.html"
            )

    assert not violations, "Frontend guardrail violations:\n" + "\n".join(violations)


def test_no_node_supply_chain_surface_in_dashboard() -> None:
    """Ensure zero npm/node_modules supply-chain surface exists in dashboard/."""
    forbidden_paths = (
        DASHBOARD_DIR / "package.json",
        DASHBOARD_DIR / "package-lock.json",
        DASHBOARD_DIR / "node_modules",
    )
    present = [str(p.relative_to(PROJECT_ROOT)) for p in forbidden_paths if p.exists()]
    assert not present, f"Forbidden Node/NPM artifacts present: {present}"
