"""Rewrite the rendered `llms.txt` in the order of the site's sidebars.

Quarto's `website: llms-txt` writes a Markdown copy of every page and an
`llms.txt` that lists them in no particular order. This script keeps the
copies and rewrites the index: the navbar pages first, then one section per
sidebar (Quickstart, Use cases, Reference), with the sidebar's own
sections and titles. `make docs` runs it after `quarto render`.

Usage: `python docs/llms_txt.py` from the repository root.
"""

import re
import tomllib
from pathlib import Path

import yaml

DOCS = Path(__file__).parent
ROOT = DOCS.parent

# Where a coding agent should start, under the description.
START = [
    "Start with Basics: `print(hk.plan(model, batch, likelihood))` shows what",
    "`hk.kfac(model, batches, likelihood)` or `hk.diagonal(...)` will compute,",
    "and why. **hessiankit** returns Hessian approximations (sums over the",
    "data, with their total weight), not posteriors or predictions: From",
    "factors to predictions builds both in plain torch. Use cases has one page",
    "per kind of model. A new approximation is a `Reduction`: see Your own",
    "approximation.",
]

# One line per task: what to pass, and the page that shows it.
COMMON_TASKS = [
    "- Classification (cross-entropy): `hk.Categorical()`; logits"
    " `[N, C, H, W]` take `class_dim=1`. See Classifiers.",
    "- Regression (squared error): `hk.Gaussian(sigma=...)`, with `event_dim=`"
    " for the channels of a pixel. See Diffusion models.",
    "- Binary labels or preference pairs: `hk.Bernoulli()`. See Reward models.",
    '- Padded sequences: `position_mask=lambda x: x["attention_mask"]`;'
    " void labels: `ignore_index=-100`. See LLMs (causal LM) and Encoders"
    " with LoRA (use_cases/llm.py, use_cases/encoder.py).",
    "- A model that returns a dict or an object:"
    " `forward=lambda m, x: m(**x).logits`.",
    "- A loader that yields dicts: wrap it, e.g."
    ' `batches = ((b["x"], b["y"]) for b in loader)`; batches are'
    " `(inputs, targets)` or `(inputs, targets, weights)`.",
    '- Last-layer Laplace: `layers=["<name of the last layer>"]`.',
    "- A posterior, the prior precision, and predictions (linearized, probit,"
    " Monte Carlo, per-pixel variance): see From factors to predictions"
    " (quickstart/predictions.py).",
    "- EKFAC (KFAC's eigenbases, the GGN's diagonal in them, exact trace):"
    " `hk.ekfac(model, batches, likelihood)`, two passes, so `batches` is a"
    " list or a `DataLoader`. See EKFAC (quickstart/ekfac.py).",
    "- A layer's whole GGN block: `hk.dense(model, batches, likelihood,"
    " layers=[...])`; its top eigenpairs: `hk.low_rank(result.dense, k)` or"
    " `hk.low_rank(result.ekfac, k)`. See Dense blocks and Low-rank.",
    "- A layer type without a rule: a `LayerRule` in"
    " `rules={**hk.DEFAULT_RULES, MyLayer: MyRule()}`. See Your own layers.",
]

# What goes wrong silently, or nearly so.
GOTCHAS = [
    "- Call `model.eval()` first. In training mode, batch norm couples the"
    " examples and dropout is random; the calls warn (`hk.HessiankitWarning`).",
    "- Batches are `(inputs, targets)` tuples (a third entry is per-example"
    " weights), not dicts.",
    "- Built-in rules cover `nn.Linear`, `nn.Conv1d`, `nn.Conv2d`, the weight"
    " and bias of `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm` and"
    " `nn.BatchNorm1d/2d/3d`, and their subclasses. Layers without a rule"
    " (`nn.Embedding`, `nn.MultiheadAttention`, a model's own norm class such"
    " as `LlamaRMSNorm`), frozen, tied or reused layers are left out and"
    " listed in `result.uncovered`; check it.",
    "- Exact factors take one backward pass per output position and class."
    " Above `hk.EXACT_MAX_PASSES` (64) on the first batch, the default"
    " switches to Monte Carlo; `result.fisher` and `result.mc_samples` say"
    " which.",
    "- KFAC's form: with one output position, a layer takes reduce when its"
    " gradients add up over its positions, as in a pooled CNN (coherence `r`,"
    " the trace of reduce's `G` over expand's, above 4), else expand; with"
    " several output positions (tokens, pixels), expand."
    " `hk.plan` marks layers with `2 <= r <= 8` with `*`, where the better"
    " form is unclear, and prints `form={layer: form}` to flip only those;"
    ' layers a `form` mapping leaves out keep the choice of `form="auto"`.'
    ' A forced `form="reduce"` warns where the gradients cancel (reward'
    " pairs, attention keys). `result.kron[name].form` records it.",
    "- Hugging Face causal-LM labels are unshifted: shift them (label `t` is"
    " token `t + 1`) before passing them, or every mask is one token off.",
    "- Results are sums: divide by `total_weight` for the per-example average."
    " For a posterior, the precision is `n_data * sum / total_weight + tau`"
    " for the diagonal, and `n_data * (G / W) ⊗ (A / W) + tau * I` for KFAC,"
    " `W` the `total_weight` (per group for a grouped convolution). For"
    " EKFAC it is `(Q_G ⊗ Q_A) diag(n_data * scale / W + tau) (Q_G ⊗ Q_A)ᵀ`.",
    "- For a diagonal posterior of a conv net, use `hk.diagonal`: KFAC's"
    " diagonal can be far from the exact one there.",
]

# One line per hand-written page, after its link.
DESCRIPTIONS = {
    "index.qmd": "What **hessiankit** computes, and a first example.",
    "why.qmd": "Why another library: what the Laplace approximation needs,"
    " and how other libraries compare.",
    "quickstart/basics.py": "One call over all batches: `hk.kfac`,"
    " `hk.diagonal`, `hk.plan`, the defaults and how to override them.",
    "quickstart/factors.py": "The GGN from exact output factors: the loss"
    " Hessian in the outputs as a sum of outer products, likelihood objects.",
    "quickstart/fisher.py": 'The Fisher by Monte Carlo (`fisher="mc"`):'
    " when `hk.kfac` and the other one-call functions pick it, `mc_samples`,"
    " generators.",
    "quickstart/empirical.py": "The empirical Fisher"
    ' (`fisher="empirical"`): the gradient outer product, and how far it is'
    " from the GGN.",
    "quickstart/any_loss.py": "Any loss: `hk.from_dense`, `hk.FromLoss`,"
    " `hk.FromHessian`, and the signed GGN of a loss that isn't convex.",
    "quickstart/diagonal.py": "The GGN diagonal (`hk.diagonal`), then with"
    " `hk.compute`: several positions, signed factors, models that return"
    " more than a tensor.",
    "quickstart/kfac.py": "KFAC (`hk.kfac`): its factors, expand and"
    " reduce, a Kronecker Laplace posterior, grouped convolutions.",
    "quickstart/ekfac.py": "EKFAC (`hk.ekfac`): KFAC's eigenbases with the"
    " GGN's diagonal in them, two passes, its posterior.",
    "quickstart/dense.py": "Dense blocks (`hk.dense`): each layer's whole GGN"
    " block, its posterior, and the memory limit.",
    "quickstart/low_rank.py": "Low-rank (`hk.low_rank`): the top eigenpairs"
    " of EKFAC or dense blocks across layers.",
    "quickstart/masks.py": "Masks and per-example weights: padding, void"
    " labels, weighted examples.",
    "quickstart/predictions.py": "From the diagonal, KFAC, EKFAC, dense or"
    " low-rank blocks to a"
    " posterior, the prior precision by marginal likelihood, and linearized"
    " predictions (probit, Monte Carlo, per-pixel variance), in plain torch.",
    "quickstart/by_hand.py": "`hk.compute`: one batch, with every choice"
    " passed in.",
    "quickstart/differentiating.py": "Gradients through the result, for"
    " marginal-likelihood training (`create_graph=True`).",
    "quickstart/layers.py": "A `LayerRule` for a layer type without one, and"
    " how to test it.",
    "quickstart/extending.py": "A `Reduction` of one's own: the protocol,"
    " `hk.estimate`, `hessiankit.testing.check_reduction`, unit-wise blocks,"
    " and KFOC by power iteration over several passes.",
    "conventions.qmd": "Every formula, the masks' rules, KFAC's form, EKFAC,"
    " dense and low-rank blocks,"
    " bfloat16 and float16 models, and the correspondence with Curvlinops and"
    " BackPACK.",
    "use_cases/classifier.py": "A CNN classifier: pooled convolutions take"
    " KFAC's reduce form; a closed-form check of the head's diagonal.",
    "use_cases/encoder.py": "A BERT classifier with LoRA: dict inputs,"
    " `forward=`, `position_mask=` for padding.",
    "use_cases/llm.py": "A causal LM with LoRA: shifted labels, `-100` on the"
    " prompt, Monte Carlo over a vocabulary.",
    "use_cases/segmentation.py": "A SegFormer: logits `[N, C, H, W]`, void"
    " pixels, upsampled outputs, and a finer mask per layer.",
    "use_cases/diffusion.py": "A denoiser with a Gaussian likelihood over"
    " pixels, and how far KFAC is from the exact diagonal.",
    "use_cases/reward.py": "A reward model on preference pairs: why KFAC's"
    " reduce form fails there, and the exact diagonal.",
}

# The reference's pages that hold several names.
REFERENCE_PAGES = {
    "index": "Every public name, by section.",
    "one_call": "The one-call functions `kfac`, `ekfac`, `diagonal`, `dense`"
    " and `estimate`, which take all the batches with defaults, and `plan`.",
    "likelihoods": "The built-in likelihoods: `Categorical`, `Bernoulli`,"
    " `Gaussian`, `FromHessian`, `FromLoss`.",
}


def reference_description(href: str) -> str:
    """The first paragraph of the docstring a reference page shows."""

    import griffe

    stem = Path(href).stem

    if stem in REFERENCE_PAGES:
        return REFERENCE_PAGES[stem]

    docstring = griffe.load("hessiankit")[stem].docstring

    if docstring is None:
        return ""

    return " ".join(docstring.value.split("\n\n", 1)[0].split())


def quarto_titles(site: Path) -> dict[str, str]:
    """Page titles from Quarto's own `llms.txt`, keyed by URL."""

    text = (site / "llms.txt").read_text()
    return {
        url: title.replace("**", "")
        for title, url in re.findall(r"^- \[(.*)\]\((.*)\)$", text, re.M)
    }


def build(config: dict, reference: dict, site: Path, description: str) -> str:
    """The new `llms.txt`, from the site config and the rendered `site`."""

    base = config["website"]["site-url"].rstrip("/")
    titles = quarto_titles(site)
    lines = ["# hessiankit", "", f"> {description}", "", *START, ""]
    lines += ["## Common tasks", "", *COMMON_TASKS, ""]
    lines += ["## Gotchas", "", *GOTCHAS, ""]

    def link(href: str, text: str | None, sidebar_title: str) -> str:
        page = Path(href).with_suffix(".llms.md").as_posix()

        if not (site / page).is_file():
            raise FileNotFoundError(
                f"no Markdown copy of {href}: {site / page}"
            )

        url = f"{base}/{page}"
        if text is None and Path(href).stem == "index":
            text = sidebar_title

        title = text or titles.get(url) or Path(href).stem

        if href.startswith("reference/"):
            about = reference_description(href)
        else:
            about = DESCRIPTIONS[href]

        return f"- [{title}]({url}): {about}"

    def walk(contents: list, sidebar_title: str) -> None:
        for item in contents:
            if isinstance(item, str):
                lines.append(link(item, None, sidebar_title))

            elif "href" in item:
                lines.append(
                    link(item["href"], item.get("text"), sidebar_title)
                )

            else:
                if "section" in item:
                    lines.extend(["", f"### {item['section']}", ""])

                walk(item["contents"], sidebar_title)

    sidebars = [*config["website"]["sidebar"], reference]
    in_sidebars = {
        href
        for sidebar in sidebars
        for href in re.findall(
            r"[\w./-]+\.(?:qmd|py)", str(sidebar["contents"])
        )
    }

    for item in config["website"]["navbar"]["left"]:
        if item["href"] not in in_sidebars:
            lines.append(link(item["href"], item.get("text"), ""))

    for sidebar in sidebars:
        lines.extend(["", f"## {sidebar['title']}", ""])
        walk(sidebar["contents"], sidebar["title"])

    text = "\n".join(lines) + "\n"
    return re.sub(r"\n{3,}", "\n\n", text)


def main() -> None:
    """Rewrite `docs/_site/llms.txt`."""

    config = yaml.safe_load((DOCS / "_quarto.yml").read_text())
    reference = yaml.safe_load(
        (DOCS / "reference" / "_sidebar.yml").read_text()
    )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    site = DOCS / config["project"]["output-dir"]

    text = build(
        config, reference["website"]["sidebar"][0], site, project["description"]
    )
    (site / "llms.txt").write_text(text)


if __name__ == "__main__":
    main()
