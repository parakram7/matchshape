import numpy as np
import pytest

from matchshape.homography import (Calibration, compute_homography, default_pitch_corners, image_to_pitch,
                                   on_pitch, pitch_to_image)
from matchshape.synthetic import synthetic_calibration


def test_clicked_corners_map_to_pitch_corners():
    cal = synthetic_calibration()
    H = cal.homography()
    mapped = image_to_pitch(H, cal.image_points)
    assert np.allclose(mapped, default_pitch_corners(105, 68), atol=1e-3)


def test_round_trip_pitch_to_image_and_back():
    H = synthetic_calibration().homography()
    points = np.array([[52.5, 34.0], [10.0, 5.0], [100.0, 60.0]])
    back = image_to_pitch(H, pitch_to_image(H, points))
    assert np.allclose(back, points, atol=1e-3)


def test_empty_input_gives_empty_output():
    H = synthetic_calibration().homography()
    assert image_to_pitch(H, []).shape == (0, 2)


def test_three_points_in_a_line_are_rejected():
    with pytest.raises(ValueError):
        compute_homography([[0, 0], [1, 1], [2, 2], [0, 5]], default_pitch_corners(105, 68))


def test_on_pitch_uses_margin():
    inside = on_pitch([[50, 30], [-2, 30], [-5, 30], [50, 72]], 105, 68, margin=3)
    assert inside.tolist() == [True, True, False, False]


def test_calibration_save_and_load(tmp_path):
    cal = synthetic_calibration()
    cal.save(tmp_path / "cal.json")
    loaded = Calibration.load(tmp_path / "cal.json")
    assert np.allclose(loaded.homography(), cal.homography())
