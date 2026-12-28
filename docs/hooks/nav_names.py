"""Name the sidebar's groups for assistive technology.

A section with its own page gets a link and, beside it, a label that opens the group. Material leaves that label
empty but for its arrow, so a keyboard reader lands on something nameless, and the group's <nav>, which takes its
name from the label, has none either. This puts the section's title into the label as hidden text; both read it.
The breadcrumb gets its own name too, because Material calls it "Navigation" like the menu, and so do the groups of
the contents list, whose headings may read like a group of the menu ("Patterning").
"""

from __future__ import annotations

import re

TITLE = re.compile(r'<label class="md-nav__title" for="(__nav_[\d_]+)">\s*<span class="md-nav__icon md-icon"></span>\s*(.*?)\s*</label>', re.S)
CONTENTS = re.compile(r'(<nav class="md-nav" aria-label="(?:(?!, on this page")[^"])*)">')
ARROW = re.compile(r'(<label class="md-nav__link[^"]*" for="(__nav_[\d_]+)" id="\2_label"[^>]*>)(\s*<span class="md-nav__icon md-icon"></span>\s*</label>)')


def name_groups(html: str) -> str:
    titles = dict(TITLE.findall(html))
    html = html.replace('<nav class="md-path" aria-label="Navigation"', '<nav class="md-path" aria-label="Breadcrumbs"')
    html = CONTENTS.sub(r'\1, on this page">', html)
    return ARROW.sub(lambda m: f'{m[1]}<span class="huv-sr-only">{titles[m[2]]}</span>{m[3]}' if m[2] in titles else m[0], html)


def on_post_page(output: str, **kwargs) -> str:
    return name_groups(output)


def on_post_template(output_content: str, template_name: str, **kwargs) -> str:
    return name_groups(output_content) if template_name == "404.html" else output_content
