"""Run quartodoc with this repo's parser options, then fix its in-page links.

A `Returns:` or `Yields:` section here is one value whose text wraps over
several lines. Griffe's default reads each line as its own value, one table row
each, and quartodoc has no setting for it, so the option goes into its defaults
table.

quartodoc's summary table of a class's attributes (its properties, say) links
each name to a section on the page, but it renders sections only for methods.
After the build, a link to an anchor that the page doesn't have becomes the
name in code.
"""

import re
import sys
from pathlib import Path

import quartodoc.parsers
from quartodoc.__main__ import cli

REFERENCE = Path(__file__).parent / "reference"
LINK = re.compile(r"\[([^\]]+)\]\(#([^)\s]+)\)")
ANCHOR = re.compile(r"\{\s*#([^}\s]+)\s*\}")


def unlink_missing_anchors(page: Path) -> None:
    """Make each `[name](#anchor)` to a missing anchor the name in code."""

    text = page.read_text()
    anchors = set(ANCHOR.findall(text))

    def fix(m: re.Match[str]) -> str:
        return m.group(0) if m.group(2) in anchors else f"`{m.group(1)}`"

    fixed = LINK.sub(fix, text)

    if fixed != text:
        page.write_text(fixed)


if __name__ == "__main__":
    quartodoc.parsers.DEFAULT_OPTIONS["google"] = {
        "returns_multiple_items": False
    }
    cli(standalone_mode=False)

    if sys.argv[1:2] == ["build"]:
        for page in REFERENCE.glob("*.qmd"):
            unlink_missing_anchors(page)
