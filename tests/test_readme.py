import contextlib
import io
import pathlib
import re
import warnings

import hessiankit as hk

ROOT = pathlib.Path(__file__).parents[1]


def first_python_block() -> str:
    text = (ROOT / "README.md").read_text()
    found = re.search(r"```python\n(.*?)```", text, re.DOTALL)

    assert found is not None, "the README has no ```python block"

    return found.group(1)


def test_readme_example_runs_in_eval_mode():
    out = io.StringIO()

    with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile(first_python_block(), "README.md", "exec"), {})

    training = [
        w
        for w in caught
        if issubclass(w.category, hk.HessiankitWarning) and "training mode" in str(w.message)
    ]

    assert out.getvalue().strip()
    assert training == []
