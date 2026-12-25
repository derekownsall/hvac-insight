"""Repository-wide hygiene checks: UTF-8 (no BOM / no mojibake), CSP-safe templates, no innerHTML, no leaked PII."""
from __future__ import annotations

import hashlib
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT_EXTS = {".py", ".js", ".css", ".html", ".md", ".toml", ".json", ".yml"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "node_modules"}
MOJIBAKE = ("\u00c2\u00b0", "\u00e2\u20ac\u201d", "\u00e2\u20ac\u201c", "\u00e2\u02c6\u2019", "\u00c3\u2014", "\u00ce\u00a3")

# Salted SHA-256 digests of lowercased 1-word, 2-word, and path tokens that must never appear in the public repo.
_PII_SALT = "hvac-insight-pii-guard-v1:"
_BANNED_TOKEN_DIGESTS = frozenset({
    "299aa8dcc6e0ca1c8f8d40f85997ab59ff149e0149f4444a64c51864e0f877bd",
    "2d36675cd5448044eab11dab430c68c9afa99d6bb9ce4a05cbcd1409c314d94c",
    "44493e740dbd28507d615b1b55b6bcc23ce8b01afe6f802f792b2fffe7967809",
    "5e95a0f8025de539d958490cfcc8453aa24bd54e99a2a37211088e0a5e25325f",
    "60e3c8974301d2406d4dba6d53decbbc5facc076173690a64be7f8ca90c3c4d4",
    "7bd8172d419cff8d2eed3c9b2ad3e48abbd62fd41685017a46bc91b6e7a3c2f2",
    "afd5b9314ab136ed8df749751619bfb78e1956dc1229732ee77e2004986aba6f",
    "d45f57187581d90cb0a14979a3555633f7694265978d074ef7fdc4910842fafb",
    "d5c46111e6929f425726cc1a1d5fe441a9ad31b71d194907c8ef19bd73c24e94",
    "e7adba271590c2f8e443191be0dafc0f4e0520516f7dffd70553e200b58b22aa",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_BSLASH_PATH_RE = re.compile(r"[a-z0-9_.-]+(?:\\+[a-z0-9_.-]+)+")
_FSLASH_PATH_RE = re.compile(r"[a-z0-9_.-]+(?:/+[a-z0-9_.-]+)+")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS = (".example", ".invalid", ".test", ".localhost", "example.com", "example.org", "example.net")
_PHONE_RE = re.compile(r"(?:\(\d{3}\)\s*|\b\d{3}-)\d{3}-\d{4}\b")
_MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
_SAFE_MAC_PREFIXES = ("aa:bb:cc:dd:ee:", "00:00:", "11:22:", "de:ad:be:ef:")
_PRIVKEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?<![A-Za-z0-9])(?:ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b")
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\+Users\\+([^\s\"'<>`\\]+)", re.IGNORECASE)
_SAFE_USER_PLACEHOLDERS = {"<name>", "<user>", "<username>", "yourname", "username", "user", "example"}


def _salted_digest(token: str) -> str:
    return hashlib.sha256((_PII_SALT + token).encode("utf-8")).hexdigest()


def find_pii_hits(txt: str, *, include_generic: bool = True) -> list[str]:
    """Return descriptions of any banned PII tokens (via salted SHA-256) or generic secret/PII patterns."""
    hits: list[str] = []
    lower = txt.lower()

    words = _WORD_RE.findall(lower)
    for w in words:
        d = _salted_digest(w)
        if d in _BANNED_TOKEN_DIGESTS:
            hits.append(f"banned token digest {d[:12]}")
            break
    if not hits:
        for a, b in zip(words, words[1:]):
            d = _salted_digest(f"{a} {b}")
            if d in _BANNED_TOKEN_DIGESTS:
                hits.append(f"banned phrase digest {d[:12]}")
                break
    if not hits:
        for pat, sep in ((_BSLASH_PATH_RE, "\\"), (_FSLASH_PATH_RE, "/")):
            for m in pat.finditer(lower):
                segs = [s for s in m.group(0).split(sep) if s]
                for a, b in zip(segs, segs[1:]):
                    d = _salted_digest(f"{a}{sep}{b}")
                    if d in _BANNED_TOKEN_DIGESTS:
                        hits.append(f"banned path digest {d[:12]}")
                        break
                if hits:
                    break
            if hits:
                break

    if include_generic:
        for m in _EMAIL_RE.finditer(txt):
            dom = m.group(1).lower()
            if not any(dom == s or dom.endswith(s) for s in _SAFE_EMAIL_DOMAINS):
                hits.append(f"email {m.group(0)!r}")
                break
        for m in _PHONE_RE.finditer(txt):
            if not m.group(0).startswith(("555-", "(555)")):
                hits.append(f"phone {m.group(0)!r}")
                break
        for m in _MAC_RE.finditer(txt):
            norm = m.group(0).lower().replace("-", ":")
            if not norm.startswith(_SAFE_MAC_PREFIXES):
                hits.append(f"mac {m.group(0)!r}")
                break
        m_key = _PRIVKEY_RE.search(txt)
        if m_key:
            hits.append("private key or cloud token")
        for m in _WIN_USER_PATH_RE.finditer(txt):
            if m.group(1).lower() not in _SAFE_USER_PLACEHOLDERS:
                hits.append(f"windows user path {m.group(0)!r}")
                break

    return hits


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
        if p.name == "echarts.min.js":
            continue
        txt = p.read_text(encoding="utf-8")
        hits = find_pii_hits(txt, include_generic=(p.name != "test_repo_hygiene.py"))
        if hits:
            offenders.append(f"{p.relative_to(ROOT)}: {', '.join(hits)}")
    assert not offenders, "\n".join(offenders)
