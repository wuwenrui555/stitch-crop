import math


def make_grid(
    names: list[str],
    *,
    layout: list[list[str | None]] | None = None,
    ncol: int | None = None,
    nrow: int | None = None,
) -> list[list[str | None]]:
    """Arrange core names into a 2D grid layout.

    Priority order: ``layout`` > ``ncol`` > ``nrow`` > auto (near-square).

    Parameters
    ----------
    names : list[str]
        Core IDs to arrange. Every name must appear in the result exactly once.
    layout : list[list[str | None]], optional
        Fully custom 2D arrangement. Use ``None`` for intentionally empty cells.
        Every element of ``names`` must appear exactly once across all rows.
        Ignored when other options are set — this takes highest priority.
    ncol : int, optional
        Number of columns. Cores are placed left-to-right, top-to-bottom.
        Ignored when ``layout`` is provided.
    nrow : int, optional
        Number of rows. Derives ``ncol = ceil(n / nrow)``.
        Ignored when ``layout`` or ``ncol`` is provided.

    Returns
    -------
    list[list[str | None]]
        2D grid where each inner list is a row of core IDs.
        The last row may be shorter than the others when the total count
        is not divisible by ``ncol``.

    Raises
    ------
    ValueError
        When ``layout`` is provided but its names do not match ``names``.

    Examples
    --------
    Auto near-square layout for 6 cores:

    >>> make_grid(["a", "b", "c", "d", "e", "f"])
    [['a', 'b', 'c'], ['d', 'e', 'f']]

    Fixed number of columns:

    >>> make_grid(["a", "b", "c", "d", "e"], ncol=2)
    [['a', 'b'], ['c', 'd'], ['e']]

    Fully custom layout with an empty cell:

    >>> make_grid(["a", "b", "c"], layout=[["a", "b"], ["c", None]])
    [['a', 'b'], ['c', None]]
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
