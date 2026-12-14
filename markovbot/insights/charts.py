"""Static PNG charts for Discord embeds in Discord's dark theme (see
theme.py). Thin marks, recessive hairline grid, one y-axis, legend for
2+ series, selective end labels, a fixed categorical order validated on
the card surface. The embed text carries the
exact numbers, standing in for the table view a static image lacks."""

from __future__ import annotations

import functools
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Callable, ParamSpec, Sequence

from .. import i18n
from .theme import HAIRLINE as AXIS
from .theme import INK, MUTED, SERIES, SURFACE, TRACK as GRID
from .theme import INK_2 as INK_SECONDARY

WIDTH_PX, HEIGHT_PX, DPI = 1000, 460, 100
BAR_MAX_PX = 24


# matplotlib caches open font files per thread, and every font brings its
# fallback faces along: charts drawn on many worker threads run the process
# out of file handles. pyplot is not thread-safe either.
_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="charts")
P = ParamSpec("P")


def _on_chart_thread(draw: Callable[P, bytes]) -> Callable[P, bytes]:
    """Runs ``draw`` on the one chart thread and waits for its image."""

    @functools.wraps(draw)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> bytes:
        return _THREAD.submit(draw, *args, **kwargs).result()

    return wrapper


_FONTS_READY = False


def _fonts() -> None:
    """Use the cards' faces: Inter for text, Instrument Serif for titles,
    with the cards' fallback faces for characters Inter lacks."""
    global _FONTS_READY
    if _FONTS_READY:
        return
    from pathlib import Path

    import matplotlib
    from matplotlib import font_manager

    fonts = Path(__file__).resolve().parent.parent / "assets" / "fonts"
    for name in ("Inter.ttf", "InstrumentSerif-Regular.ttf"):
        font_manager.fontManager.addfont(str(fonts / name))
    from .glyphs import matplotlib_families

    matplotlib.rcParams["font.family"] = ["Inter", *matplotlib_families(), "DejaVu Sans"]
    _FONTS_READY = True


def _short(label: str, limit: int = 22) -> str:
    return label if len(label) <= limit else label[: limit - 1].rstrip() + "…"


def _figure(title: str, subtitle: str | None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _fonts()

    fig, ax = plt.subplots(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    fig.text(0.012, 0.965, title, color=INK, fontsize=22, family="Instrument Serif", va="top")
    if subtitle:
        fig.text(0.012, 0.87, subtitle, color=INK_SECONDARY, fontsize=10.5, va="top")
    fig.subplots_adjust(left=0.07, right=0.86, top=0.76, bottom=0.12)
    return fig, ax, plt


def _y_formatter(percent: bool, lang: str = "en"):
    from matplotlib.ticker import FuncFormatter

    if percent:
        def fmt_percent(value, _):
            # As few decimals as keep the tick exact (0.25% stays 0.25%).
            for decimals in (0, 1, 2):
                if abs(value * 100 - round(value * 100, decimals)) < 1e-6:
                    break
            return i18n.pct(lang, value, decimals)

        return FuncFormatter(fmt_percent)

    def fmt(value, _):
        if abs(value) >= 10_000:
            return i18n.num(lang, value / 1000) + ("B" if lang == "tr" else "K")
        return i18n.num(lang, value)

    return FuncFormatter(fmt)


def _date_formatter(lang: str):
    """Concise date ticks with month names in the server's language: the
    year (or month) is written out only on the first tick and where it
    changes, so ticks never collide at any span."""
    import matplotlib.dates as mdates
    from matplotlib.ticker import Formatter

    def month(d) -> str:
        return i18n.month_name(lang, d.month, short=True)

    class LocalizedConcise(Formatter):
        def __call__(self, value, pos=None):
            return i18n.fmt_date(lang, mdates.num2date(value))

        def format_ticks(self, values):
            days = [mdates.num2date(v) for v in values]
            if any(d.hour or d.minute for d in days):
                return [
                    i18n.fmt_date(lang, d, "day_month") if i == 0 or (d.hour, d.minute) == (0, 0)
                    else f"{d.hour:02d}:{d.minute:02d}"
                    for i, d in enumerate(days)
                ]
            if all(d.day == 1 and d.month == 1 for d in days):
                return [str(d.year) for d in days]
            if all(d.day == 1 for d in days):
                return [
                    str(d.year) if d.month == 1
                    else i18n.fmt_date(lang, d, "month") if i == 0
                    else month(d)
                    for i, d in enumerate(days)
                ]
            return [
                i18n.fmt_date(lang, d, "day_month") if i == 0
                else month(d) if d.day == 1
                else str(d.day)
                for i, d in enumerate(days)
            ]

    return LocalizedConcise()


def _date_axis(ax, x: Sequence[datetime], lang: str = "en"):
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(_date_formatter(lang))


def _save(fig, plt, scale: float = 1.0) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor=SURFACE, dpi=DPI * scale)
    plt.close(fig)
    return buffer.getvalue()


@_on_chart_thread
def line_chart(
    x: Sequence,
    series: Sequence[tuple[str, Sequence[float]]],
    title: str,
    subtitle: str | None = None,
    *,
    percent: bool = False,
    dates: bool = True,
    lang: str = "en",
    scale: float = 1.0,
) -> bytes:
    """Lines over a shared x axis; at most 8 series (callers fold the
    rest), each in its fixed categorical slot."""
    fig, ax, plt = _figure(title, subtitle)
    series = list(series)[: len(SERIES)]
    import numpy as np

    finite = [np.nanmax(values) for _, values in series if len(values) and not np.all(np.isnan(values))]
    top = max(finite, default=1) or 1
    ends = []
    for slot, (label, values) in enumerate(series):
        color = SERIES[slot]
        ax.plot(
            x, values, color=color, linewidth=2, solid_joinstyle="round",
            solid_capstyle="round", label=_short(label), zorder=3,
        )
        valid = [i for i, v in enumerate(values) if v == v]  # skip NaN gaps
        if valid:
            last = valid[-1]
            ax.scatter(
                [x[last]], [values[last]], s=64, color=color, edgecolors=SURFACE,
                linewidths=2, zorder=4,
            )
            ends.append((values[last], label, x[last]))
    ax.set_ylim(bottom=0, top=top * 1.12)
    ax.yaxis.set_major_formatter(_y_formatter(percent, lang))
    if dates and len(x):
        _date_axis(ax, x, lang)
    if len(series) >= 2:
        legend = ax.legend(
            loc="upper left", bbox_to_anchor=(0.0, 1.12), ncol=min(len(series), 5),
            frameon=False, fontsize=10, labelcolor=INK_SECONDARY, handlelength=1.6,
            columnspacing=1.4,
        )
        for handle in legend.legend_handles:
            handle.set_linewidth(3)
    # End labels only where they don't collide; the legend always holds.
    if len(series) <= 4:
        placed: list[float] = []
        for value, label, at in sorted(ends, key=lambda e: -e[0]):
            if all(abs(value - other) > top * 0.07 for other in placed):
                ax.annotate(
                    _short(label, 16) if len(series) > 1 else _fmt(value, percent, lang),
                    (at, value), xytext=(10, 0), textcoords="offset points",
                    color=INK_SECONDARY, fontsize=10, va="center",
                    annotation_clip=False,
                )
                placed.append(value)
    return _save(fig, plt, scale)


def _fmt(value: float, percent: bool, lang: str = "en") -> str:
    return i18n.pct(lang, value, 1) if percent else i18n.num(lang, value)


@_on_chart_thread
def column_chart(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    subtitle: str | None = None,
    *,
    highlight: int | None = None,
    percent: bool = False,
    label_every: int = 1,
    lang: str = "en",
    scale: float = 1.0,
) -> bytes:
    """One series of columns: 4px rounded top, square at the baseline,
    capped at 24px wide; ``highlight`` gets its value printed on the cap."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig, ax, plt = _figure(title, subtitle)
    n = max(len(values), 1)
    plot_px = WIDTH_PX * (0.86 - 0.07)
    slot_px = plot_px / n
    width = min(0.8, BAR_MAX_PX / slot_px)
    top = max(values, default=1) or 1
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, top * 1.15)
    # Corner radius in data units: 4px both ways.
    radius_x = 4 / slot_px
    radius_y = 4 / (HEIGHT_PX * (0.76 - 0.12)) * top * 1.15
    for i, value in enumerate(values):
        if value <= 0:
            continue
        color = SERIES[0]
        left = i - width / 2
        r = min(radius_x, width / 2)
        ry = min(radius_y, value)
        ax.add_patch(
            FancyBboxPatch(
                (left, 0), width, value,
                boxstyle=f"round,pad=0,rounding_size={r}",
                mutation_aspect=ry / r if r else 1,
                linewidth=0, facecolor=color, zorder=3,
            )
        )
        ax.add_patch(
            Rectangle((left, 0), width, min(value, value - ry), linewidth=0,
                      facecolor=color, zorder=3)
        )
        if highlight == i:
            ax.annotate(
                _fmt(value, percent, lang), (i, value), xytext=(0, 5),
                textcoords="offset points", ha="center", color=INK, fontsize=10,
            )
    ax.set_xticks(range(n))
    ax.set_xticklabels(
        [label if i % label_every == 0 else "" for i, label in enumerate(labels)],
        fontsize=9.5,
    )
    ax.yaxis.set_major_formatter(_y_formatter(percent, lang))
    return _save(fig, plt, scale)


@_on_chart_thread
def area_chart(
    x: Sequence[datetime],
    values: Sequence[float],
    title: str,
    subtitle: str | None = None,
    *,
    average_label: str | None = None,
    lang: str = "en",
    scale: float = 1.0,
) -> bytes:
    """One series over time as a line over a gradient-filled area, with a
    dashed average line and the peak marked and labeled."""
    import matplotlib.dates as mdates
    import numpy as np
    from matplotlib.colors import to_rgb

    fig, ax, plt = _figure(title, subtitle)
    fig.subplots_adjust(right=0.9)
    color = SERIES[0]
    y = np.asarray(values, dtype=np.float64)
    if len(y) == 0:
        return _save(fig, plt, scale)
    top = float(y.max()) or 1.0
    xs = mdates.date2num(list(x))

    ax.plot(
        x, y, color=color, linewidth=2.2, solid_joinstyle="round",
        solid_capstyle="round", zorder=4,
    )
    if len(y) >= 2:
        # A vertical gradient (stronger under the peaks) clipped to the area.
        area = ax.fill_between(x, y, 0, color="none", linewidth=0)
        gradient = np.zeros((256, 1, 4))
        gradient[:, 0, :3] = to_rgb(color)
        gradient[:, 0, 3] = np.linspace(0.0, 0.6, 256) ** 1.3
        image = ax.imshow(
            gradient, aspect="auto", origin="lower", interpolation="bicubic",
            extent=(xs[0], xs[-1], 0, top), zorder=3,
        )
        image.set_clip_path(area.get_paths()[0], transform=ax.transData)
        ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, top * 1.22)

    mean = float(y.mean())
    if mean >= 0.05 and len(y) >= 3:
        ax.axhline(mean, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=2)
        ax.annotate(
            average_label or _fmt(mean, False, lang), (1.0, mean), xycoords=("axes fraction", "data"),
            xytext=(8, 0), textcoords="offset points", color=MUTED, fontsize=9.5,
            va="center", annotation_clip=False,
        )

    peak = int(np.argmax(y))
    if y[peak] > 0:
        ax.scatter([x[peak]], [y[peak]], s=90, color=color, edgecolors=SURFACE, linewidths=2.5, zorder=5)
        ax.scatter([x[peak]], [y[peak]], s=260, color=color, alpha=0.18, linewidths=0, zorder=4)
        ha = "right" if peak > len(y) * 0.85 else "left" if peak < len(y) * 0.15 else "center"
        ax.annotate(
            _fmt(float(y[peak]), False, lang), (x[peak], y[peak]), xytext=(0, 11),
            textcoords="offset points", ha=ha, color=INK, fontsize=11.5,
            annotation_clip=False, zorder=6,
        )
    if peak != len(y) - 1:
        ax.scatter([x[-1]], [y[-1]], s=40, color=color, edgecolors=SURFACE, linewidths=2, zorder=5)

    ax.yaxis.set_major_formatter(_y_formatter(False, lang))
    from matplotlib.ticker import MaxNLocator

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    _date_axis(ax, x, lang)
    return _save(fig, plt, scale)
