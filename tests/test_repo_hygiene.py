"""Repository-wide hygiene checks: UTF-8 (no BOM / no mojibake), CSP-safe templates, no innerHTML, no leaked PII."""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT_EXTS = {".py", ".js", ".css", ".html", ".md", ".toml", ".json", ".yml"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "node_modules"}
MOJIBAKE = ("\u00c2\u00b0", "\u00e2\u20ac\u201d", "\u00e2\u20ac\u201c", "\u00e2\u02c6\u2019", "\u00c3\u2014", "\u00ce\u00a3")
PII_PATTERNS = re.compile(
    r"Mount\s+Sterling|Clark\s+Energy|Holzapfel|White\s+Turley|PC\\\\Eric|ThermostatSpike|\bKIOB\b",
    re.IGNORECASE,
)


def _iter_repo_files():
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in TEXT_EXTS:
            continue
        rel_parts = p.relative_to(ROOT).parts
        if any((part in SKIP_DIRS or (part.startswith(".") and part != ".github")) for part in rel_parts):
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "docs" and rel_parts[1] == "superpowers":
            continue
        yield p


def test_no_utf8_bom_or_mojibake():
    offenders = []
    for p in _iter_repo_files():
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            offenders.append(f"{p.relative_to(ROOT)}: starts with UTF-8 BOM")
        txt = raw.decode("utf-8")
        if p.name != "test_repo_hygiene.py" and p.name != "ci.yml":
            for seq in MOJIBAKE:
                if seq in txt:
                    offenders.append(f"{p.relative_to(ROOT)}: contains mojibake {seq!r}")
                    break
    assert not offenders, "\n".join(offenders)


def test_templates_have_no_inline_scripts_for_csp():
    tpl_dir = ROOT / "hvac" / "web" / "templates"
    offenders = []
    for tpl in sorted(tpl_dir.glob("*.html")):
        txt = tpl.read_text(encoding="utf-8")
        for m in re.finditer(r"<script\b([^>]*)>", txt, flags=re.IGNORECASE):
            if "src=" not in m.group(1).lower():
                offenders.append(f"{tpl.name}: inline <script> without src= violates CSP")
    assert not offenders, "\n".join(offenders)


def test_static_js_never_uses_innerhtml():
    static_dir = ROOT / "hvac" / "web" / "static"
    offenders = []
    for js in sorted(static_dir.glob("*.js")):
        if js.name == "echarts.min.js":
            continue
        txt = js.read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            if banned in txt:
                offenders.append(f"{js.name}: uses {banned}")
    assert not offenders, "\n".join(offenders)


def test_no_owner_pii_in_source_docs_or_tests():
    offenders = []
    for p in _iter_repo_files():
        if p.name in ("test_repo_hygiene.py", "test_web_core.py"):
            continue
        txt = p.read_text(encoding="utf-8")
        m = PII_PATTERNS.search(txt)
        if m:
            offenders.append(f"{p.relative_to(ROOT)}: matched PII pattern {m.group(0)!r}")
    assert not offenders, "\n".join(offenders)
