# Task breakdown

Each step from the plan, split into small tasks. `[x]` = done in the starter
code, `[ ]` = for you to do (mostly testing on real footage and tuning).

## 1. Project setup
- [x] Create folders: `matchshape/` (code), `scripts/` (commands), `tests/`, `data/`, `outputs/`, `docs/`
- [x] Write `requirements.txt` with free libraries only (NumPy, OpenCV, Ultralytics, pytest)
- [x] Add `.gitignore` so videos, outputs and model weights don't go into git
- [x] Write the README
- [ ] Create the virtual environment and install requirements on your laptop (see README)
- [ ] `git init` and make a first commit

## 2. Load video, step through frames, save samples
- [x] `video_info()` – read fps, frame count, size
- [x] `iter_frames()` – loop over frames, with `step` to skip frames for speed
- [x] `save_sample_frames()` + `scripts/extract_frames.py`
- [ ] Film a test video **on a tripod, landscape, from as high as possible**
- [ ] Run `extract_frames.py` and look at the frames: is the whole pitch visible? Is it sharp?

## 3. Detect players
- [x] `Detection` class with a `foot` point (bottom-centre of the box)
- [x] `YoloPersonDetector` (YOLOv8n) and `HogPersonDetector` fallback
- [ ] Run the detector on 5 sample frames and count: how many players were missed? Any false boxes?
- [ ] Try `--imgsz 1280` vs `1920`, and `--model yolov8s.pt`; note speed vs. players found
- [ ] Tune `--confidence` (lower finds more players but more junk)

## 4. Separate teams by shirt colour
- [x] `shirt_colour()` – median colour of the shirt area, grass removed, in Lab space
- [x] `TeamClassifier` – k-means into 3 groups; group closest to `--our-colour` is "ours"
- [ ] Check the printed cluster colours make sense for your match
- [ ] Watch with `--show`: are any of our players drawn grey (wrong team)? Adjust `--our-colour` / `--max-colour-distance`
- [ ] Stretch: let the user click one of our players instead of typing a colour

## 5. Homography to a top-down pitch
- [x] `compute_homography()`, `image_to_pitch()`, `pitch_to_image()`
- [x] `scripts/calibrate.py` – click 4 points, save `calibration.json`, show a check picture
- [x] Remove people off the pitch (coaches, subs) with `on_pitch()`
- [ ] Measure (or look up) your school pitch's real length and width
- [ ] Calibrate and check the red lines sit on the real lines
- [ ] Test accuracy: stand a friend on a known spot (e.g. penalty spot) and compare

## 6. Defensive and midfield lines
- [x] `group_lines()` – simple rule: goalkeeper, then N deepest = defenders, next M = midfielders
- [x] Draw lines on the camera frame and on the pitch diagram
- [x] Gap = average midfield depth − average defensive depth (metres)
- [ ] Set `--defenders` / `--midfielders` to your formation
- [ ] Stretch: split lines at the biggest depth jump instead of by count (copes better with missed players)
- [ ] Stretch: use the *deepest* defender (offside line) instead of the average

## 7. Flag big gaps and export moments
- [x] `GapFlagger` – smoothing, threshold, minimum duration
- [x] Save a picture and a clip of each flagged moment; `events.csv` and `frames.csv`
- [x] `--show --pause-on-flag` live mode
- [ ] Watch the clips with the coach: which flags were real, which were mistakes?
- [ ] Tune `--threshold`, `--min-duration`, `--smoothing`
- [ ] Stretch: mark "we lost the ball" moments by hand (a list of times) and only flag gaps within ~10 s after them
- [ ] Stretch: detect the ball (YOLO class 32 "sports ball") – hard on phone footage, try it and measure

## 8. Tests and README
- [x] Tests for homography, line grouping, flagging, team colours
- [x] End-to-end test on a synthetic video with a known gap
- [ ] Replace the synthetic README images with screenshots from a real match
- [ ] Ask the coach to follow the README without help and note where they get stuck
