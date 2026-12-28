"""Tests for ``scripts/check_site_links.py`` on a small site."""

from __future__ import annotations

from pathlib import Path

import check_site_links
import pytest

HOME = """<html><head><link rel="canonical" href="https://a.example/lab/"><link rel="stylesheet" href="css/x.css">
<script src="js/x.js"></script><script>var t = '<a href="made-by-a-script.html">';</script></head>
<body><!-- <a href="commented-out/"> --><h1 id="top">Home</h1>
<a href="guide/">a folder</a> <a href='guide/#mask%20plane'>a place</a> <a href="#top">here</a> <a href="https://b.example/x">elsewhere</a>
<a href="mailto:a@example.org">mail</a> <img src="img/a%20b.svg#only-light" data-huv-still="img/still.svg" srcset="img/still.svg 1x, img/a%20b.svg 2x">
</body></html>"""
GUIDE = '<h2 id="mask plane">x</h2><a href="..">home</a><a href="/lab/">home again</a><a href="../guide/index.html">self</a>'


@pytest.fixture()
def site(tmp_path: Path) -> Path:
    files = {"index.html": HOME, "guide/index.html": GUIDE, "404.html": '<a href="/lab/guide/">guide</a>', "js/x.js": "", "img/a b.svg": "",
             "img/still.svg": "", "css/x.css": "/* url(gone.svg) */ a { src: url('f.woff2'); b: url(data:x) }", "css/f.woff2": ""}
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def test_a_sound_site(site: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert check_site_links.main([str(site)]) == 0
    assert "14 addresses inside the site, 0 dead" in capsys.readouterr().out


@pytest.mark.parametrize(("markup", "reason"), [
    ('<a href="../pipeline.md">', "../pipeline.md: no such file"),
    ('<a href="../docs">', "../docs: no such file"),
    ('<a href="../#bottom">', "../#bottom: no such place on the page"),
    ('<a href="../../other/">', "../../other/: outside the site"),
    ('<img src="../img/gone.svg">', "../img/gone.svg: no such file"),
    ('<source srcset="../img/still.svg, ../img/gone.svg 2x">', "../img/gone.svg: no such file"),
    ('<script defer src="../js/gone.js"></script>', "../js/gone.js: no such file"),
])
def test_what_a_reader_would_miss(site: Path, capsys: pytest.CaptureFixture[str], markup: str, reason: str) -> None:
    (site / "guide/index.html").write_text(GUIDE + markup, encoding="utf-8")
    assert check_site_links.main([str(site)]) == 1
    out = capsys.readouterr().out
    assert reason in out and "(on /lab/guide/)" in out and "1 dead" in out


def test_a_missing_font(site: Path) -> None:
    (site / "css/f.woff2").unlink()
    assert check_site_links.main([str(site)]) == 1


def test_no_site(tmp_path: Path) -> None:
    assert check_site_links.main([str(tmp_path)]) == 2
    assert check_site_links.main([]) == 2
