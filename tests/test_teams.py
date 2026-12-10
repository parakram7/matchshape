import numpy as np
import pytest

from matchshape.detect import Detection
from matchshape.synthetic import OPPONENT_RGB, OUR_RGB, REFEREE_RGB, demo_players, render_scene, synthetic_calibration
from matchshape.teams import TeamClassifier, parse_colour, rgb_to_lab, shirt_colour


def test_parse_colour_formats():
    assert parse_colour("#ff0000") == (255, 0, 0)
    assert parse_colour("10, 20, 30") == (10, 20, 30)
    assert parse_colour("Red") == parse_colour("red")
    with pytest.raises(ValueError):
        parse_colour("not-a-colour")


def test_shirt_colour_ignores_grass_around_the_player():
    frame = np.full((100, 60, 3), (50, 140, 50), np.uint8)  # all grass
    frame[20:50, 25:35] = (30, 30, 220)  # thin red shirt in the middle (BGR)
    colour = shirt_colour(frame, Detection(10, 5, 50, 95))
    assert np.linalg.norm(colour - rgb_to_lab((220, 30, 30))) < 10


def test_box_of_only_grass_has_no_colour():
    frame = np.full((100, 60, 3), (50, 140, 50), np.uint8)
    assert shirt_colour(frame, Detection(10, 5, 50, 95)) is None


def test_clustering_finds_our_team_in_a_synthetic_frame():
    frame, detections = render_scene(demo_players(), synthetic_calibration())
    colours = [shirt_colour(frame, d) for d in detections]
    classifier = TeamClassifier(parse_colour("red")).fit(colours)
    labels = [classifier.predict(c) for c in colours]
    assert labels.count("ours") == 11  # the synthetic red team has 11 players
    assert classifier.predict(rgb_to_lab(OPPONENT_RGB)) == "other"
    assert classifier.predict(rgb_to_lab(REFEREE_RGB)) == "other"
    assert classifier.predict(rgb_to_lab(OUR_RGB)) == "ours"
