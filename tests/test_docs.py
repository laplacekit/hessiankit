import importlib.util
import pathlib
import re
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).parents[1]
DOCS = ROOT / "docs"

BINARY = {".png", ".ttf", ".woff2"}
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


def llms_txt():
    spec = importlib.util.spec_from_file_location("llms_txt", DOCS / "llms_txt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


QUICKSTART = [
    "quickstart/basics.py",
    (
        "Hessian type",
        [
            "quickstart/factors.py",
            "quickstart/fisher.py",
            "quickstart/empirical.py",
            "quickstart/any_loss.py",
        ],
    ),
    (
        "Hessian factorization",
        [
            "quickstart/diagonal.py",
            "quickstart/kfac.py",
            "quickstart/ekfac.py",
            "quickstart/dense.py",
            "quickstart/low_rank.py",
        ],
    ),
    (
        "More",
        [
            "quickstart/error.py",
            "quickstart/masks.py",
            "quickstart/by_hand.py",
            "quickstart/differentiating.py",
            "conventions.qmd",
        ],
    ),
    ("Extending", ["quickstart/layers.py", "quickstart/extending.py"]),
]


def test_quickstart_sidebar_by_hessian_type_and_factorization():
    sidebars = {s["id"]: s for s in config()["website"]["sidebar"]}
    layout = [
        (item["section"], hrefs(item["contents"])) if "section" in item else item["href"]
        for item in sidebars["quickstart"]["contents"]
    ]

    assert layout == QUICKSTART


# Mentions of laplacekit on hessiankit's own pages: each must link to laplacekit's site,
# so a reader never takes it for this library. Count per page.
LAPLACEKIT_LINK = re.compile(r"\[\*\*laplacekit\*\*\]\(https://laplacekit\.org[^)]*\)")
ALLOWED_LAPLACEKIT = {"quickstart/basics.py": 1}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_laplacekit_only_where_meant(page):
    name = page.relative_to(DOCS).as_posix()
    text = page.read_text().replace("hessiankit.laplacekit.org", "")
    linked = len(LAPLACEKIT_LINK.findall(text))

    assert "laplacekit" not in LAPLACEKIT_LINK.sub("", text).lower()
    assert linked == ALLOWED_LAPLACEKIT.get(name, 0)


# hessiankit gives Hessian approximations; posteriors and predictions are laplacekit's.
# Only the sentences that say so may name them.
NO_POSTERIOR = re.compile(r"posterior|predictive|marginal.likelihood", re.IGNORECASE)
SCOPE_SENTENCES = {
    "README.md": [
        "<code><b>hessiankit</b></code> gives the Hessian approximation, not the posterior"
        " or the predictions",
    ],
}
NO_POSTERIOR_FILES = [
    *PAGES,
    DOCS / "conventions.qmd",
    DOCS / "index.qmd",
    DOCS / "why.qmd",
    ROOT / "README.md",
]


@pytest.mark.parametrize("path", NO_POSTERIOR_FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_posterior_on_pages(path):
    text = path.read_text()

    for sentence in SCOPE_SENTENCES.get(path.name, []):
        assert sentence in text
        text = text.replace(sentence, "")

    assert NO_POSTERIOR.findall(text) == []


@pytest.mark.parametrize("name", USE_CASES)
def test_use_case_opening_names_hessiankit(name):
    lines = (DOCS / "use_cases" / f"{name}.py").read_text().splitlines()
    end = lines.index("# ---", 2)
    opening = " ".join(lines[end + 1 : end + 4])

    assert "**hessiankit**" in opening


def test_llms_txt_describes_every_page():
    module = llms_txt()
    navbar = config()["website"]["navbar"]["left"]
    pages = {href for href in sidebar_pages() + hrefs(navbar) if local(href)}

    assert set(module.DESCRIPTIONS) == pages
    assert all(text and "\n" not in text for text in module.DESCRIPTIONS.values())


def test_llms_txt_common_tasks_and_gotchas():
    module = llms_txt()
    tasks = " ".join(module.COMMON_TASKS)
    gotchas = " ".join(module.GOTCHAS)

    for needle in ("Gaussian(sigma=", "llm", '(b["x"], b["y"])', "error.py", "Categorical"):
        assert needle in tasks

    for needle in ("eval()", "(inputs, targets)", "uncovered", "EXACT_MAX_PASSES", "reduce"):
        assert needle in gotchas


def test_llms_txt_reference_descriptions():
    pytest.importorskip("griffe")
    module = llms_txt()
    reference = yaml.safe_load((DOCS / "reference" / "_sidebar.yml").read_text())
    pages = hrefs(reference["website"]["sidebar"][0]["contents"])

    missing = [p for p in pages if not module.reference_description(p)]
    assert missing == []


def support_table(path: pathlib.Path) -> list[str]:
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Hessian type |"))
    end = next(i for i in range(start, len(lines)) if not lines[i].startswith("|"))

    return lines[start:end]


def test_readme_and_home_have_the_same_per_layer_table():
    table = support_table(ROOT / "README.md")

    assert table == support_table(DOCS / "index.qmd")
    assert table[0].split("|")[2:-1] == [
        " Diagonal ",
        " KFAC ",
        " EKFAC ",
        " Dense block ",
        " Low-rank ",
    ]

    # The cells say only yes or no; the calls are named once, in the text under the table.
    cells = [c.strip() for row in table[2:] for c in row.split("|")[2:-1]]

    assert set(cells) == {"✅", "❌"}
    assert table[3].startswith("| Monte Carlo Fisher, ")

    for path in (ROOT / "README.md", DOCS / "index.qmd"):
        text = path.read_text()

        assert "the blocks between layers are not computed" in text
        assert "`hk.diagonal`, `hk.kfac`, `hk.ekfac`, `hk.dense` and `hk.low_rank`" in text


@pytest.mark.parametrize(
    "page,call",
    [
        ("diagonal.py", "hk.diagonal("),
        ("kfac.py", "hk.kfac("),
        ("ekfac.py", "hk.ekfac("),
        ("dense.py", "hk.dense("),
        ("low_rank.py", "hk.low_rank("),
    ],
)
def test_factorization_pages_open_with_the_front_door(page, call):
    text = (DOCS / "quickstart" / page).read_text()
    cells = text.split("# %%")
    first_code = next(c for c in cells[1:] if not c.startswith(" [markdown]"))
    opener = cells[1]

    assert call in first_code
    assert "hk.compute(" not in first_code
    assert "by_hand.py" not in opener
