import numpy as np
import pytest

from matchshape.lines import group_lines


def back_four_and_midfield(gap, defend_left=True):
    """GK at 5 m, back four at 20 m, midfield four at 20 + gap m (from our goal)."""
    depths = [5] + [20] * 4 + [20 + gap] * 4 + [60, 60]
    ys = [34, 10, 25, 43, 58, 10, 25, 43, 58, 25, 43]
    xs = [d if defend_left else 105 - d for d in depths]
    return np.column_stack([xs, ys]).astype(float)


def test_gap_measured_in_metres():
    shape = group_lines(back_four_and_midfield(17))
    assert shape.gap == pytest.approx(17)
    assert shape.goalkeeper_idx == 0
    assert len(shape.defender_idx) == 4 and len(shape.midfielder_idx) == 4


def test_works_when_defending_the_right_goal():
    shape = group_lines(back_four_and_midfield(12, defend_left=False), our_goal="right")
    assert shape.gap == pytest.approx(12)


def test_three_at_the_back():
    shape = group_lines(back_four_and_midfield(15), n_defenders=3, n_midfielders=5)
    assert len(shape.defender_idx) == 3


def test_no_goalkeeper_when_deepest_player_is_close_to_the_line():
    positions = back_four_and_midfield(15)[1:]  # remove the keeper
    shape = group_lines(positions)
    assert shape.goalkeeper_idx is None
    assert shape.gap == pytest.approx(15)


def test_too_few_players_gives_no_gap():
    assert group_lines([[20, 30], [21, 40], [35, 30]]).gap is None  # only one "midfielder"
    assert group_lines([]).gap is None
