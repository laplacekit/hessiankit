import importlib.util
import pathlib
import re
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).parents[1]
DOCS = ROOT / "docs"

BINARY = {".png", ".woff2"}
HOME_PATH = re.compile(r"/Users/|/home/|~/")


def config() -> dict:
    return yaml.safe_load((DOCS / "_quarto.yml").read_text())


def hrefs(items: list) -> list[str]:
    """Every `href` in a sidebar or navbar, through nested sections."""

    found = []

    for item in items:
        if isinstance(item, str):
            found.append(item)

        elif "href" in item:
            found.append(item["href"])

        elif "contents" in item:
            found.extend(hrefs(item["contents"]))

    return found


def sidebar_pages() -> list[str]:
    """Every `href` in the site's sidebars."""

    return [
        href for sidebar in config()["website"]["sidebar"] for href in hrefs(sidebar["contents"])
    ]


def local(href: str) -> bool:
    """A page of this site that is written by hand (the reference is generated)."""

    return "://" not in href and not href.startswith("reference/")


def docs_files() -> list[pathlib.Path]:
    """The text files under `docs/` that git would commit (build outputs are ignored)."""

    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "docs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    files = [ROOT / name for name in listed.stdout.splitlines()]

    return [p for p in files if p.is_file() and p.suffix not in BINARY]


def test_sidebar_pages_exist():
    pages = sidebar_pages()

    assert pages
    assert [href for href in pages if not (DOCS / href).is_file()] == []


def test_navbar_pages_exist():
    navbar = config()["website"]["navbar"]
    pages = [href for href in hrefs(navbar["left"] + navbar["right"]) if local(href)]

    assert [item["text"] for item in navbar["left"]] == [
        "Home",
        "Quickstart",
        "Use cases",
        "Why",
        "Reference",
    ]
    assert [href for href in pages if not (DOCS / href).is_file()] == []


def test_quickstart_pages_in_sidebar_and_rendered():
    sidebar = set(sidebar_pages())
    pages = {p.relative_to(DOCS).as_posix() for p in (DOCS / "quickstart").glob("*.py")}

    assert pages
    assert pages <= sidebar
    assert "quickstart/*.py" in config()["project"]["render"]


USE_CASES = ["classifier", "encoder", "llm", "segmentation", "diffusion", "reward"]


def test_use_case_pages_in_their_sidebar_and_rendered():
    sidebars = {s["id"]: s for s in config()["website"]["sidebar"]}
    pages = hrefs(sidebars["use-cases"]["contents"])

    assert pages == [f"use_cases/{name}.py" for name in USE_CASES]
    assert {p.stem for p in (DOCS / "use_cases").glob("*.py")} == set(USE_CASES)
    assert "use_cases/*.py" in config()["project"]["render"]


PAGES = sorted([*(DOCS / "quickstart").glob("*.py"), *(DOCS / "use_cases").glob("*.py")])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_page_front_matter(page):
    lines = page.read_text().splitlines()

    assert lines[:2] == ["# %% [markdown]", "# ---"]

    end = lines.index("# ---", 2)
    front = "\n".join(line.removeprefix("#").removeprefix(" ") for line in lines[2:end])
    meta = yaml.safe_load(front)

    assert isinstance(meta.get("title"), str) and meta["title"]


def test_no_curvature_word():
    # The frozen outputs are what the pages printed, so they are left out here.
    files = [p for p in docs_files() if "_freeze" not in p.parts]

    assert files
    assert [p for p in files if "curvature" in p.read_text().lower()] == []


def test_no_home_paths():
    # The frozen outputs are committed too, so they must not carry a local path.
    assert [p for p in docs_files() if HOME_PATH.search(p.read_text())] == []


def test_agents_md_leads_to_the_front_door():
    text = (ROOT / "AGENTS.md").read_text()
    section = text.split("## Using hessiankit", 1)[1].split("\n## ", 1)[0]

    for name in ("hk.plan", "hk.kfac", "hk.diagonal", "uncovered", "forward=", "position_mask="):
        assert name in section


def test_llms_txt_starts_an_agent_at_the_front_door():
    spec = importlib.util.spec_from_file_location("llms_txt", DOCS / "llms_txt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = " ".join(module.START)

    for name in ("hk.plan", "hk.kfac", "hk.diagonal", "Use cases"):
        assert name in start
