import math


def make_grid(
    names: list[str],
    *,
    layout: list[list[str | None]] | None = None,
    ncol: int | None = None,
    nrow: int | None = None,
) -> list[list[str | None]]:
    """
    Arrange core names into a 2D grid.

    Priority: layout > ncol > nrow > auto (near-square).

    Parameters
    ----------
    names : list[str]
        Core IDs to arrange.
    layout : list[list[str | None]], optional
        Fully custom 2D arrangement. Use None for empty cells.
        Every name must appear exactly once.
    ncol : int, optional
        Number of columns. Rows are filled left-to-right, top-to-bottom.
    nrow : int, optional
        Number of rows. Derives ncol = ceil(n / nrow).
    """
    n = len(names)

    if layout is not None:
        flat = [name for row in layout for name in row if name is not None]
        if sorted(flat) != sorted(names):
            raise ValueError(
                "Names in layout do not match provided names.\n"
                f"  Extra in layout: {set(flat) - set(names)}\n"
                f"  Missing from layout: {set(names) - set(flat)}"
            )
        return layout

    if ncol is not None:
        pass
    elif nrow is not None:
        ncol = math.ceil(n / nrow)
    else:
        ncol = math.ceil(math.sqrt(n))

    return [names[i : i + ncol] for i in range(0, n, ncol)]
