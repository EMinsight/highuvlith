"""Tests for nav_names.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

from nav_names import name_groups, on_post_template

GROUP = '''<div class="md-nav__link md-nav__container"><a href="sources/" class="md-nav__link "><span class="md-ellipsis">Sources</span></a>
<label class="md-nav__link " for="__nav_5_9" id="__nav_5_9_label" tabindex="0">
  <span class="md-nav__icon md-icon"></span>
</label></div>
<nav class="md-nav" data-md-level="2" aria-labelledby="__nav_5_9_label" aria-expanded="false">
<label class="md-nav__title" for="__nav_5_9">
  <span class="md-nav__icon md-icon"></span>
  Excimer &amp; lamp lines
</label></nav>'''


def test_the_arrow_label_carries_the_title_once() -> None:
    html = name_groups(GROUP)
    assert '<label class="md-nav__link " for="__nav_5_9" id="__nav_5_9_label" tabindex="0"><span class="huv-sr-only">Excimer &amp; lamp lines</span>' in html
    assert name_groups(html) == html


def test_a_label_with_text_or_without_a_group_is_left_alone() -> None:
    plain = GROUP.replace('<span class="md-nav__icon md-icon"></span>\n</label></div>', '<span class="md-ellipsis">Sources</span> <span class="md-nav__icon md-icon"></span>\n</label></div>')
    assert name_groups(plain) == plain
    lone = GROUP.split("<nav")[0]
    assert name_groups(lone) == lone


def test_only_the_not_found_template_is_touched() -> None:
    assert on_post_template(GROUP, template_name="sitemap.xml") == GROUP
    assert "huv-sr-only" in on_post_template(GROUP, template_name="404.html")


def test_the_breadcrumb_is_not_called_like_the_menu() -> None:
    assert name_groups('<nav class="md-path" aria-label="Navigation" >') == '<nav class="md-path" aria-label="Breadcrumbs" >'


def test_a_group_of_the_contents_list_says_where_it_is() -> None:
    html = name_groups('<nav class="md-nav" aria-label="Patterning">')
    assert html == '<nav class="md-nav" aria-label="Patterning, on this page">' == name_groups(html)
    whole = '<nav class="md-nav md-nav--secondary" aria-label="On this page">'
    assert name_groups(whole) == whole
