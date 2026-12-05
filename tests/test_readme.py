import contextlib
import io
import pathlib
import re

ROOT = pathlib.Path(__file__).parents[1]


def first_python_block() -> str:
    text = (ROOT / "README.md").read_text()
    found = re.search(r"```python\n(.*?)```", text, re.DOTALL)

    assert found is not None, "the README has no ```python block"

    return found.group(1)


def test_readme_example_runs():
    out = io.StringIO()

    with contextlib.redirect_stdout(out):
        exec(compile(first_python_block(), "README.md", "exec"), {})

    assert out.getvalue().strip()
