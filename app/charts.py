"""Render a result set as a bar chart, or say why it cannot be one.

Charting arbitrary query output means guessing which column is the label and
which is the value. The guess here is deliberately narrow - the first text
column and the first numeric one - and when the shape does not fit,
:class:`ChartUnavailable` says so.

That refusal is the useful part. A chart drawn from a guess that was wrong is
worse than no chart: it is a picture that looks authoritative and says
something untrue, and nobody checks a picture against the SQL.

``matplotlib`` is an optional dependency and is imported inside the function,
so the API runs without it and only the chart route is unavailable.
"""

from __future__ import annotations

import io

from .db import QueryResult

__all__ = ["render_bar_chart", "ChartUnavailable", "pick_columns"]

MAX_BARS = 25


class ChartUnavailable(ValueError):
    """These rows cannot sensibly be drawn as a bar chart."""


def pick_columns(result: QueryResult) -> tuple[int, int]:
    """Return ``(label_index, value_index)`` or raise.

    Numeric detection is by value, not by column name: SQLite will hand back
    whatever the expression produced, and an alias called ``revenue`` can
    still be a string.
    """
    if not result.rows:
        raise ChartUnavailable("the query returned no rows")
    if len(result.columns) < 2:
        raise ChartUnavailable(
            f"a bar chart needs a label column and a numeric column, "
            f"got {len(result.columns)} column(s)"
        )

    first = result.rows[0]
    numeric = [i for i, value in enumerate(first) if isinstance(value, (int, float))]
    textual = [i for i, value in enumerate(first) if isinstance(value, str)]

    if not numeric:
        raise ChartUnavailable("no numeric column to plot")
    if not textual:
        # All-numeric output - two measures, no dimension. Plotting one
        # against row position would be meaningless.
        raise ChartUnavailable("no label column to plot against")

    return textual[0], numeric[0]


def render_bar_chart(result: QueryResult, *, title: str = "") -> bytes:
    """Render a PNG. Raises :class:`ChartUnavailable` if the shape does not fit."""
    label_index, value_index = pick_columns(result)

    try:
        import matplotlib

        matplotlib.use("Agg")  # no display on a server
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ChartUnavailable(
            "charts need the optional matplotlib dependency: pip install '.[charts]'"
        ) from exc

    rows = result.rows[:MAX_BARS]
    labels = [str(row[label_index]) for row in rows]
    values = [float(row[value_index]) for row in rows]

    height = max(2.5, 0.38 * len(rows) + 1.2)
    figure, axes = plt.subplots(figsize=(9, height), dpi=130)

    # Horizontal bars, because category labels are words and words do not fit
    # under vertical bars without being rotated into illegibility.
    positions = range(len(rows))
    axes.barh(list(positions), values, color="#2f6f4f")
    axes.set_yticks(list(positions), labels)
    axes.invert_yaxis()  # largest first, reading top to bottom
    axes.set_xlabel(result.columns[value_index])

    if title:
        axes.set_title(title[:90], loc="left")
    if len(result.rows) > MAX_BARS:
        axes.set_xlabel(
            f"{result.columns[value_index]}  "
            f"(showing {MAX_BARS} of {len(result.rows)} rows)"
        )

    axes.grid(axis="x", alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    # Explicit close: a figure left open leaks until the process restarts,
    # and a chart endpoint under load restarts slower than it leaks.
    plt.close(figure)
    return buffer.getvalue()
