import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).parents[1]


def test_public_names():
    import hessiankit as hk

    assert set(hk.__all__) >= {
        "HessiankitError",
        "UnsupportedLayerError",
        "CaptureError",
        "FunctionalReuseError",
        "FactorError",
    }
    assert issubclass(hk.FunctionalReuseError, hk.CaptureError)


def names_private_torch(line: str) -> bool:
    """Whether a line names a private torch module or attribute (dunders are public)."""

    if re.search(r"\btorch(\.\w+)*\._(?!_)\w", line):
        return True

    imported = re.search(r"\bfrom\s+torch(\.\w+)*\s+import\s+([^#]*)", line)
    if imported is None:
        return False

    names = [part.split()[0] for part in imported.group(2).strip("() ").split(",") if part.strip()]
    return any(re.match(r"_(?!_)", name) for name in names)


@pytest.mark.parametrize(
    "line",
    [
        "from torch._C import x",
        "import torch._dynamo",
        "from torch.utils._pytree import tree_map",
        "y = torch._C._foo()",
        "from torch import _C",
        "from torch.utils import _pytree",
        "from torch import nn, _C",
        "from torch import (nn, _C)",
        "from torch.utils import _pytree as pytree",
    ],
)
def test_guard_flags_private(line):
    assert names_private_torch(line)


@pytest.mark.parametrize(
    "line",
    [
        "import torch",
        "import torch.nn",
        "x = torch.nn.functional.relu(y)",
        "from torch import nn",
        "from torch.nn import functional as F",
        "v = torch.__version__",
        "from torch import (nn, Tensor)",
    ],
)
def test_guard_passes_public(line):
    assert not names_private_torch(line)


def test_no_private_torch_imports():
    src = ROOT / "src" / "hessiankit"
    bad = [
        f"{p.name}:{i}"
        for p in src.rglob("*.py")
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if names_private_torch(line)
    ]
    assert not bad


def test_no_curvature_word():
    files = [*(ROOT / "src").rglob("*.py"), ROOT / "README.md"]
    assert not [p for p in files if "curvature" in p.read_text().lower()]
