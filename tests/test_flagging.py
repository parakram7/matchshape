from matchshape.flagging import GapFlagger


def run(gaps, **kwargs):
    flagger = GapFlagger(**kwargs)
    events = [e for i, g in enumerate(gaps) if (e := flagger.update(i, g))]
    last = flagger.finish()
    return events + ([last] if last else [])


def test_one_long_gap_gives_one_event():
    gaps = [10] * 10 + [20] * 10 + [10] * 10
    events = run(gaps, threshold_m=15, min_frames=3, smoothing_window=3)
    assert len(events) == 1
    assert events[0].peak_gap == 20
    assert 9 <= events[0].start_frame <= 12 and 18 <= events[0].end_frame <= 21


def test_single_glitch_frame_is_ignored():
    gaps = [10] * 10 + [40] + [10] * 10
    assert run(gaps, threshold_m=15, min_frames=3, smoothing_window=5) == []


def test_event_still_open_at_end_of_video_is_reported():
    events = run([10] * 5 + [20] * 10, threshold_m=15, min_frames=3, smoothing_window=1)
    assert len(events) == 1 and events[0].end_frame == 14


def test_losing_sight_of_the_lines_ends_the_event():
    gaps = [20] * 10 + [None] * 10 + [20] * 10
    events = run(gaps, threshold_m=15, min_frames=3, smoothing_window=1, max_missing=3)
    assert len(events) == 2


def test_threshold_can_be_changed():
    gaps = [12] * 20
    assert run(gaps, threshold_m=15, min_frames=3) == []
    assert len(run(gaps, threshold_m=10, min_frames=3)) == 1
