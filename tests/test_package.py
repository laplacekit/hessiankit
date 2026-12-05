import pathlib
import re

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


def test_no_private_torch_imports():
    # Every line in src/ that names torch._ or torch.utils._ fails.
    src = ROOT / "src" / "hessiankit"
    bad = [
        f"{p.name}:{i}"
        for p in src.rglob("*.py")
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if re.search(r"\btorch(\.\w+)*\._\w", line)
    ]
    assert not bad


def test_no_curvature_word():
    files = [*(ROOT / "src").rglob("*.py"), ROOT / "README.md"]
    assert not [p for p in files if "curvature" in p.read_text().lower()]
