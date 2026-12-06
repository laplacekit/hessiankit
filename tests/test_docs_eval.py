"""Every docs example runs its model in eval mode.

The site hides warnings (`warning: false` in `_quarto.yml`), so a page that hands
hessiankit a model in training mode would render without showing the warning. This runs
the README's example, the home page's and every docs page in one subprocess, with the
training-mode warning recorded, and fails on any page that raises it. A page whose
docs-only dependency (`transformers`, `matplotlib`, ...) isn't installed is skipped.
"""

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[1]
DOCS = ROOT / "docs"

RUNNER = r"""
import json, os, runpy, sys, warnings

os.environ.setdefault("MPLBACKEND", "Agg")
import hessiankit as hk

out = {}

for path in sys.argv[1:]:
    os.chdir(os.path.dirname(path))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        try:
            runpy.run_path(path, run_name="__main__")
            status = "ran"
        except ModuleNotFoundError as error:
            status = f"missing {error.name}"
        except Exception as error:
            status = f"error {type(error).__name__}: {error}"

    training = [
        str(w.message)[:80]
        for w in caught
        if issubclass(w.category, hk.HessiankitWarning) and "training mode" in str(w.message)
    ]
    out[path] = {"status": status, "training": training}

print("RESULT" + json.dumps(out))
"""


def python_block(text: str) -> str:
    """The first ```python block of a Markdown file."""

    found = re.search(r"```python\n(.*?)```", text, re.DOTALL)

    assert found is not None

    return found.group(1)


def test_docs_examples_run_in_eval_mode(tmp_path):
    pages = sorted(DOCS.glob("quickstart/*.py")) + sorted(DOCS.glob("use_cases/*.py"))

    for name, source in (("readme", ROOT / "README.md"), ("index", DOCS / "index.qmd")):
        script = tmp_path / f"{name}.py"
        script.write_text(python_block(source.read_text()))
        pages.append(script)

    done = subprocess.run(
        [sys.executable, "-c", RUNNER, *map(str, pages)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    line = next(x for x in done.stdout.splitlines() if x.startswith("RESULT"))
    out = json.loads(line.removeprefix("RESULT"))

    errors = {p: r["status"] for p, r in out.items() if r["status"].startswith("error")}
    training = {p: r["training"] for p, r in out.items() if r["training"]}
    ran = [p for p, r in out.items() if r["status"] == "ran"]

    assert errors == {}
    assert training == {}
    assert any(p.endswith("readme.py") for p in ran) and any(p.endswith("index.py") for p in ran)
