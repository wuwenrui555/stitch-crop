import math

import pytest

from stitchcrop import make_grid


def test_auto_near_square():
    # ceil(sqrt(6)) = 3 cols → 2 rows
    grid = make_grid(["a", "b", "c", "d", "e", "f"])
    assert grid == [["a", "b", "c"], ["d", "e", "f"]]


def test_auto_perfect_square():
    grid = make_grid(["a", "b", "c", "d"])
    assert grid == [["a", "b"], ["c", "d"]]


def test_auto_single():
    grid = make_grid(["a"])
    assert grid == [["a"]]


def test_ncol():
    grid = make_grid(["a", "b", "c", "d", "e"], ncol=2)
    assert grid == [["a", "b"], ["c", "d"], ["e"]]


def test_ncol_exact():
    grid = make_grid(["a", "b", "c", "d"], ncol=4)
    assert grid == [["a", "b", "c", "d"]]


def test_nrow():
    # nrow=2 → ncol=ceil(5/2)=3
    grid = make_grid(["a", "b", "c", "d", "e"], nrow=2)
    assert grid == [["a", "b", "c"], ["d", "e"]]


def test_ncol_takes_priority_over_nrow():
    # Both provided: ncol wins
    grid = make_grid(["a", "b", "c", "d", "e", "f"], ncol=2, nrow=1)
    assert grid == [["a", "b"], ["c", "d"], ["e", "f"]]


def test_layout_custom():
    names = ["a", "b", "c"]
    layout = [["a", "b"], ["c", None]]
    assert make_grid(names, layout=layout) == layout


def test_layout_irregular_rows():
    names = ["a", "b", "c", "d", "e"]
    layout = [["a", "b", "c"], ["d", "e"]]
    assert make_grid(names, layout=layout) == layout


def test_layout_takes_priority():
    names = ["a", "b", "c", "d"]
    layout = [["a", "b"], ["c", "d"]]
    # ncol=4 should be ignored when layout is given
    assert make_grid(names, layout=layout, ncol=4) == layout


def test_layout_name_mismatch_raises():
    with pytest.raises(ValueError, match="do not match"):
        make_grid(["a", "b", "c"], layout=[["a", "b"], ["x", None]])


def test_layout_missing_name_raises():
    with pytest.raises(ValueError, match="do not match"):
        make_grid(["a", "b", "c"], layout=[["a", "b"]])


def test_all_names_present():
    names = ["x", "y", "z", "w"]
    grid = make_grid(names, ncol=2)
    flat = [n for row in grid for n in row if n is not None]
    assert sorted(flat) == sorted(names)
