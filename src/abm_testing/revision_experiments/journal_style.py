"""
Every figure is drawn at its printed width, so the point sizes set here are
the sizes a reader sees in Word at 100% zoom and on the journal page.
minimum at 300 dpi.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Text

DPI = 300
SINGLE_COLUMN = 1063 / DPI  # inches, 90 mm
FULL_PAGE = 2244 / DPI  # inches, 190 mm
WIDTHS_PX = (1063, 2244)
FONT_MIN = 9  # pt at printed size

RC = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9,
    "figure.titlesize": 10,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "patch.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.4,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,  # Embed TrueType fonts so text stays editable.
}


def apply_style():
    plt.rcParams.update(RC)


def check_figure(fig):
    """Raise if the figure is not a journal width, any text is below
    FONT_MIN, or anything drawn falls outside the canvas."""
    width_px = round(fig.get_figwidth() * DPI)
    if width_px not in WIDTHS_PX:
        raise ValueError(f"Figure width {width_px} px is not one of {WIDTHS_PX}")
    fig.canvas.draw()
    small = [
        (artist.get_text(), artist.get_fontsize())
        for artist in fig.findobj(match=Text)
        if artist.get_visible()
        and artist.get_text().strip()
        and artist.get_fontsize() < FONT_MIN
    ]
    if small:
        raise ValueError(f"Text below {FONT_MIN} pt: {small[:8]}")
    # With a fixed canvas (no tight bounding box), anything outside is cut.
    drawn = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    tol = 0.01
    if (
        drawn.x0 < -tol
        or drawn.y0 < -tol
        or drawn.x1 > width + tol
        or drawn.y1 > height + tol
    ):
        raise ValueError(
            f"Content extends past the {width:.2f} x {height:.2f} in "
            f"canvas: {drawn}"
        )


def save(fig, path):
    """Save PNG (300 dpi, exact journal width) and vector PDF beside it."""
    path = Path(path).with_suffix("")
    check_figure(fig)
    fig.savefig(path.with_suffix(".png"), dpi=DPI, facecolor="white")
    # Rasterized artists (map polygons) are embedded at 300 dpi.
    fig.savefig(path.with_suffix(".pdf"), dpi=DPI, facecolor="white")
    plt.close(fig)
    return path.with_suffix(".png")
