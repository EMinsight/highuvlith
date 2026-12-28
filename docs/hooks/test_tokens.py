"""The palette cannot fork: the CSS token block of docs/stylesheets/extra.css is exactly what
``docs/figures/tokens.py --css`` prints, every colour pair in it meets its contrast
target, and no stylesheet reads a token that does not exist. Run: python -m pytest docs/hooks -q
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSS = ROOT / "docs" / "stylesheets" / "extra.css"
TOKENS = ROOT / "docs" / "figures" / "tokens.py"
_BLOCK = re.compile(r"^/\* huv-tokens:start.*?^/\* huv-tokens:end \*/$", re.S | re.M)


def css_block() -> str:
    text = CSS.read_text(encoding="utf-8")
    blocks = _BLOCK.findall(text)
    assert len(blocks) == 1, "extra.css carries exactly one /* huv-tokens:start */ … /* huv-tokens:end */ block"
    return blocks[0]


def test_extra_css_has_one_token_block_with_every_token() -> None:
    block = css_block()
    for name in (
        "--huv-page", "--huv-chrome", "--huv-surface", "--huv-surface-2", "--huv-overlay", "--huv-code", "--huv-border",
        "--huv-border-strong", "--huv-line", "--huv-ink-strong", "--huv-ink", "--huv-ink-2", "--huv-ink-3", "--huv-link",
        "--huv-accent", "--huv-accent-ink", "--huv-on-accent", "--huv-selection", "--huv-shadow", "--huv-spectrum",
        "--huv-implemented", "--huv-simplified", "--huv-theoretical", "--huv-planned", "--huv-section", "--huv-s1",
        "--huv-s8", "--huv-fs-h1", "--huv-fs-lead", "--huv-fs-small", "--huv-fs-micro", "--huv-measure",
        "--huv-radius-pill", "--huv-hairline", "--huv-rule", "--huv-motion", "--huv-chip-tint", "--huv-chip-border",
    ):
        assert name in block, name
    assert '[data-md-color-scheme="slate"]' in block
    assert "do not edit by hand" in block


def test_token_block_is_byte_equal_to_tokens_css() -> None:
    assert tokens().css().rstrip("\n") == css_block().rstrip("\n")


def test_every_text_and_mark_colour_meets_its_contrast_target() -> None:
    """WCAG 2.2 AA in both schemes, computed from the tokens (docs/figures/tokens.py --contrast)."""
    assert tokens().main(["--contrast"]) == 0


def test_site_and_figures_draw_the_same_grade_marks() -> None:
    """extra.css draws each mark as a CSS mask, svgkit.py as a path: both from tokens.MARKS."""
    css = CSS.read_text(encoding="utf-8")
    for slug, (path, stroke, dash) in tokens().MARKS.items():
        rule = next(line for line in css.splitlines() if f'[class*="--{slug}"]' in line and "--huv-mark" in line)
        for part in (path, f"stroke-width='{stroke}'" if stroke else "", f"stroke-dasharray='{dash}'" if dash else ""):
            assert part in rule, slug


def test_stylesheets_use_only_properties_that_exist() -> None:
    """A renamed token must not leave a silent var() behind: every --huv-* read is defined somewhere."""
    css = "\n".join(p.read_text(encoding="utf-8") for p in sorted(CSS.parent.glob("*.css")))
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    scripts = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs" / "javascripts").rglob("*.js"))
    hooks = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs" / "hooks").glob("*.py") if not p.name.startswith("test_"))
    defined = set(re.findall(r"(--huv-[\w-]+)\s*:", css)) | set(re.findall(r"(--huv-[\w-]+)", scripts + hooks))
    read = set(re.findall(r"var\((--huv-[\w-]+)", css))
    assert not sorted(read - defined)


def tokens():
    spec = importlib.util.spec_from_file_location("huv_tokens", TOKENS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault("huv_tokens", module)
    spec.loader.exec_module(module)
    return module
