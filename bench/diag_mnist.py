"""The exact GGN diagonal and KFAC on MNIST: time and peak memory.

The setup of laplacekit issue #17: a 784-256-128-10 MLP trained for 2 epochs with Adam,
then the Hessian approximation over 5,000 training images in batches of 500, with the exact
categorical output factors, in float32 on the CPU; the front door's `hk.diagonal` runs too,
with its default float64 sums. Each method runs in a fresh subprocess, so
its peak resident memory is its own; the time is the median of 3 runs. BackPACK's
`DiagGGNExact` runs too when `backpack` is importable.

Run it with MNIST in torchvision's layout (`<data>/MNIST/raw/train-images-idx3-ubyte`, plain
or gzipped):

    uv run python bench/diag_mnist.py --data <data>

Not part of CI.
"""

import argparse
import gzip
import importlib.util
import json
import pathlib
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import hessiankit as hk

N_FIT = 5000
BATCH = 500
LAYERS = ["1", "3", "5"]
METHODS = [
    "baseline",
    "hessiankit diagonal",
    "hessiankit KFAC",
    "hk.diagonal, float64 sums",
    "BackPACK DiagGGNExact",
]


def mlp() -> nn.Sequential:
    """The 784-256-128-10 MLP, with the layers at `LAYERS`."""

    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def read_idx(path: pathlib.Path) -> Tensor:
    """An IDX file of unsigned bytes (MNIST's format), plain or gzipped, as a uint8 tensor."""

    gz = path.with_name(path.name + ".gz")

    if path.is_file():
        raw = path.read_bytes()
    elif gz.is_file():
        raw = gzip.decompress(gz.read_bytes())
    else:
        raise FileNotFoundError(f"neither {path} nor {gz} exists")

    ndim = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    data = torch.frombuffer(bytearray(raw[4 + 4 * ndim :]), dtype=torch.uint8)

    return data.reshape(shape)


def mnist(data: pathlib.Path, split: str = "train") -> tuple[Tensor, Tensor]:
    """The images `[N, 1, 28, 28]` of a split (`"train"` or `"t10k"`), normalized, and labels."""

    raw = data / "MNIST" / "raw"
    x = read_idx(raw / f"{split}-images-idx3-ubyte").float().div(255).sub(0.1307).div(0.3081)

    return x.unsqueeze(1), read_idx(raw / f"{split}-labels-idx1-ubyte").long()


def train(data: pathlib.Path, path: pathlib.Path) -> float:
    """Train the MLP for 2 epochs with Adam, save its state to `path`, return test accuracy."""

    x, y = mnist(data)
    torch.manual_seed(0)
    model = mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)

    for _ in range(2):
        perm = torch.randperm(x.shape[0], generator=gen)

        for i in range(0, x.shape[0], 128):
            b = perm[i : i + 128]
            opt.zero_grad()
            F.cross_entropy(model(x[b]), y[b]).backward()
            opt.step()

    torch.save(model.state_dict(), path)
    xt, yt = mnist(data, "t10k")

    with torch.no_grad():
        return (model(xt).argmax(-1) == yt).float().mean().item()


def fit_batches(data: pathlib.Path) -> list[tuple[Tensor, Tensor]]:
    """5,000 training images, drawn with a fixed seed, in batches of 500."""

    x, y = mnist(data)
    idx = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(0))[:N_FIT]

    return list(zip(x[idx].split(BATCH), y[idx].split(BATCH), strict=True))


def peak_rss_mb() -> float:
    """Peak resident memory of this process (`ru_maxrss` is bytes on macOS, KiB on Linux)."""

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def hk_diagonal(model: nn.Module, batches: list[tuple[Tensor, Tensor]]) -> Tensor:
    """The exact GGN diagonal of all parameters, per-example average, flattened."""

    def factors(f: Tensor) -> hk.OutputFactors:
        return hk.categorical(f, kind="exact")

    total = hk.Result()

    for xb, _ in batches:
        total = total + hk.compute(model, None, xb, factors, layers=LAYERS, diagonal=True)

    parts = []

    for name in LAYERS:
        d = total.diagonal[name]
        assert d.bias is not None
        parts += [d.weight.flatten() / d.total_weight, d.bias / d.total_weight]

    return torch.cat(parts)


def hk_front_diagonal(model: nn.Module, batches: list[tuple[Tensor, Tensor]]) -> Tensor:
    """The front door's diagonal (float64 sums, its default), flattened like `hk_diagonal`."""

    result = hk.diagonal(model, batches, hk.Categorical())
    parts = []

    for name in LAYERS:
        d = result.diagonal[name]
        assert d.bias is not None
        parts += [d.weight.flatten() / d.total_weight, d.bias / d.total_weight]

    return torch.cat(parts).float()


def hk_kfac(model: nn.Module, batches: list[tuple[Tensor, Tensor]]) -> None:
    """The KFAC factors (expand, exact) of all layers."""

    def factors(f: Tensor) -> hk.OutputFactors:
        return hk.categorical(f, kind="exact", grouping="columns")

    total = hk.Result()

    for xb, _ in batches:
        total = total + hk.compute(model, None, xb, factors, layers=LAYERS, kfac="expand")


def backpack_diagonal(model: nn.Module, batches: list[tuple[Tensor, Tensor]]) -> Tensor:
    """BackPACK's exact GGN diagonal, per-example average, flattened in `hk_diagonal`'s order."""

    from backpack import backpack, extend
    from backpack.extensions import DiagGGNExact

    extended = extend(model)
    loss = extend(nn.CrossEntropyLoss(reduction="sum"))
    total = [torch.zeros_like(p) for p in extended.parameters()]

    for xb, yb in batches:
        extended.zero_grad()

        with backpack(DiagGGNExact()):
            loss(extended(xb), yb).backward()

        total = [t + p.diag_ggn_exact for t, p in zip(total, extended.parameters(), strict=True)]

    return torch.cat([t.flatten() for t in total]) / N_FIT


def run_one(method: str, data: pathlib.Path, state: pathlib.Path, out: pathlib.Path) -> None:
    """Run one method 3 times in this process and print a JSON line with its numbers."""

    model = mlp()
    model.load_state_dict(torch.load(state))
    model.eval()
    batches = fit_batches(data)

    fns: dict[str, Callable[[], Tensor | None]] = {
        "baseline": lambda: None,
        "hessiankit diagonal": lambda: hk_diagonal(model, batches),
        "hessiankit KFAC": lambda: hk_kfac(model, batches),
        "hk.diagonal, float64 sums": lambda: hk_front_diagonal(model, batches),
        "BackPACK DiagGGNExact": lambda: backpack_diagonal(model, batches),
    }
    times = []
    result = None

    for _ in range(3):
        start = time.perf_counter()
        result = fns[method]()
        times.append(time.perf_counter() - start)

    if result is not None:
        torch.save(result, out)

    print(json.dumps({"time": statistics.median(times), "rss": peak_rss_mb()}))


def main() -> None:
    """Train the MLP once, run each method in its own subprocess, and print a table."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=pathlib.Path, required=True, help="MNIST root")
    parser.add_argument("--one", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--state", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=pathlib.Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = args.data.expanduser()

    if args.one is not None:
        run_one(args.one, data, args.state, args.out)
        return

    methods = METHODS[:4]

    if importlib.util.find_spec("backpack") is not None:
        methods.append(METHODS[4])

    with tempfile.TemporaryDirectory() as tmp:
        state = pathlib.Path(tmp) / "mlp.pt"
        accuracy = train(data, state)
        rows = {}

        for method in methods:
            out = pathlib.Path(tmp) / f"{method}.pt"
            command = [sys.executable, __file__, "--data", str(data), "--one", method]
            command += ["--state", str(state), "--out", str(out)]
            done = subprocess.run(command, capture_output=True, text=True, check=True)
            rows[method] = json.loads(done.stdout.strip().splitlines()[-1])

            if out.is_file():
                rows[method]["result"] = torch.load(out)

    base = rows["baseline"]["rss"]
    ours = rows["hessiankit diagonal"]["result"]

    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, float32, CPU")
    print(f"MLP test accuracy after 2 epochs: {accuracy:.1%}")
    print(f"baseline process (torch, data and model loaded): {base:.0f} MB peak RSS\n")
    print("| method | median time (s) | peak RSS (MB) | over baseline (MB) | max rel diff |")
    print("|---|---|---|---|---|")

    for method in methods[1:]:
        row = rows[method]
        diff = "-"

        if "result" in row and method != "hessiankit diagonal":
            diff = f"{((row['result'] - ours).abs().max() / ours.abs().max()).item():.1e}"

        print(
            f"| {method} | {row['time']:.3f} | {row['rss']:.0f} | {row['rss'] - base:.0f} "
            f"| {diff} |"
        )


if __name__ == "__main__":
    main()
