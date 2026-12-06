"""Docs kernels: figures in Inter Display, from docs/assets/fonts.

The makefile points IPYTHONDIR here for the docs targets, so every page's kernel
runs this file first. Shipping the font makes the figures look the same on any
machine that renders the docs.
"""


def _inter_display():
    from pathlib import Path

    import matplotlib as mpl
    from matplotlib import font_manager

    fonts = Path(__file__).resolve().parents[3] / "assets" / "fonts"

    for path in sorted(fonts.glob("InterDisplay-*.ttf")):
        font_manager.fontManager.addfont(path)

    mpl.rcParams["font.family"] = "Inter Display"
    mpl.rcParams["mathtext.fontset"] = "custom"
    mpl.rcParams["mathtext.rm"] = "Inter Display"
    mpl.rcParams["mathtext.it"] = "Inter Display:italic"
    mpl.rcParams["mathtext.bf"] = "Inter Display:bold"


_inter_display()
del _inter_display
