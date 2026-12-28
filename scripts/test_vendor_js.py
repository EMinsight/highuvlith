"""The vendored JavaScript is exactly what the manifest names (scripts/vendor_js.py --check). Run: python -m pytest scripts -q"""

from __future__ import annotations

import vendor_js


def test_vendored_files_match_the_manifest(capsys) -> None:
    assert vendor_js.check() == 0, capsys.readouterr().err


def test_manifest_names_the_versions_the_scripts_request() -> None:
    scripts = vendor_js.VENDOR.parents[1] / "javascripts"
    for name, source in (("mathjax", "mathjax.js"), ("mermaid", "diagrams.js")):
        assert f"assets/vendor/{name}-{vendor_js.PACKAGES[name][0]}/" in (scripts / source).read_text(encoding="utf-8")
