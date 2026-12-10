# matchshape – see when our lines split

A free, open-source tool that takes sideline phone video of a football
(soccer) match and shows **our defensive line and midfield line**, both on
the video and on a top-down pitch diagram. It measures the **gap between
the two lines in metres** and saves pictures and short clips of every moment
the gap goes over a limit you choose (e.g. 15 m).

![A flagged moment: camera view with lines on the left, top-down diagram on the right](docs/images/demo_flagged.png)

*Blue = defensive line, amber = midfield line, magenta = goalkeeper, white = our
other players, grey = opponents/referee. The red border means the gap is over the
limit. (These example images are drawn from a synthetic test scene – replace them
with screenshots from your own matches.)*

![Same view with a compact shape: gap under the limit](docs/images/demo_ok.png)

**Try it first without a real video:** `python scripts/run_demo.py` draws a
20-second fake match, runs the whole tool on it and saves everything to
`outputs/demo_match/` (watch `annotated.mp4`). Add `--show` to watch it live.

---

## Quick start (for a coach)

You need: a laptop with Python 3.9 or newer, and a match video filmed from a
**fixed** position (see [Filming tips](#filming-tips)).

**1. Install (once).** Open a terminal in this folder and run:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

(On Windows: `.venv\Scripts\activate`.)

```bash
pip install -r requirements.txt
```

This downloads about 1 GB (mostly PyTorch, which the player detector needs).

**2. Put your video** in `data/videos/`, e.g. `data/videos/match1.mp4`.

**3. Calibrate (once per camera position).** Pick a frame where the pitch
lines are clear, then click the 4 corners of the pitch:
far-left, far-right, near-right, near-left. Use your pitch's real size:

```bash
python scripts/calibrate.py data/videos/match1.mp4 --frame 300 --length 90 --width 55
```

Press `s` to save. Two windows then let you check the result – the drawn
lines should sit on the real pitch lines:

![Calibration check: outline projected back onto the camera view (left) and the top-down warp (right)](docs/images/calibration_check.png)

In the top-down check, players look stretched – that's normal. Only the
grass is flat, which is why we use each player's *feet* to find their position.

Can't see the far corners? Click the corners of the penalty area instead and
give their coordinates (instructions at the top of `scripts/calibrate.py`).

**4. Analyse.**

```bash
python scripts/analyze.py data/videos/match1.mp4 --our-colour red --our-goal left --threshold 15 --show
```

- `--our-colour`: our shirt colour – a name (`red`, `blue`, `white`, `sky`, …), hex (`#c81e1e`) or `R,G,B`.
- `--our-goal`: which goal **we defend** as seen in the video. **Teams swap at half time** – analyse each half separately.
- `--threshold`: the gap (metres) that counts as "too big".
- `--show`: watch it live (space = pause, q = quit). Add `--pause-on-flag` to stop at each flagged moment.

**5. Look at the results** in `outputs/match1/`:

| File | What it is |
|---|---|
| `events.csv` | one row per flagged moment: start, end, biggest gap |
| `images/` | a snapshot of each moment at its biggest gap |
| `clips/` | a short video of each moment (3 s before and after) |
| `frames.csv` | the gap for every analysed frame – open in Excel/Sheets to make a graph |

---

## How it works

```
video frame ──► 1. detect people (YOLO) ──► 2. keep people on the pitch
            ──► 3. shirt colour → ours / other ──► 4. feet → metres (homography)
            ──► 5. group ours into lines ──► 6. gap > limit for long enough? → flag
```

| Step | File | Idea |
|---|---|---|
| Read video | `matchshape/video_io.py` | OpenCV gives us one image (frame) at a time. We analyse every 3rd frame by default. |
| Detect players | `matchshape/detect.py` | **YOLOv8n**, a small open-source neural network. See below. |
| Teams | `matchshape/teams.py` | Take the median colour of the shirt area of each box (grass pixels removed), group all colours into 3 clusters with **k-means**, and call the cluster nearest your colour "ours". |
| Pitch position | `matchshape/homography.py` | From your 4 clicks, OpenCV computes a **homography**: a 3×3 matrix that converts any pixel on the (flat) grass to metres on the pitch. |
| Lines | `matchshape/lines.py` | Sort our players by distance from our goal. The deepest one (if well clear and in the box) is the keeper; the next 4 are defenders, the next 4 midfielders. Each line's position is its players' average distance from goal. |
| Flagging | `matchshape/flagging.py` | Smooth the gap (median of the last 5 values) so flickering boxes don't cause false alarms; flag when it stays over the limit for ≥ 0.5 s. |

### The player detector, in brief

YOLO ("You Only Look Once") is a convolutional neural network. It looks at
the whole image once, splits it into a grid, and for every grid cell predicts
boxes plus a score for 80 kinds of object – we keep only "person". Early
layers respond to edges and colours, later layers to body parts and whole
people. It was trained on everyday photos (the COCO dataset), so it knows
people, not footballers specifically. The "n" (nano) version is small
(~3 million numbers, 6 MB file, downloaded automatically on first run) and
runs on an ordinary laptop. For more accuracy try `--model yolov8s.pt`
(slower). If you can't install PyTorch, `--detector hog` uses OpenCV's old
built-in people detector – no download, but it misses many players.

Licences: OpenCV and NumPy are BSD-style; Ultralytics YOLO is AGPL-3.0 (free
and open source; if you ever publish a modified version as a service you must
share your code too).

---

## When the results are unreliable (read this!)

This is a measuring tool built on several guesses stacked together. Treat the
numbers as a **guide to find moments worth watching**, not as exact facts.

**Camera**
- **The camera must not move.** One calibration only fits one camera position
  and zoom. If the phone pans to follow play, every position is wrong. Use a tripod.
- **Low camera angle = big errors on the far side.** Filmed from head height,
  one pixel on the far touchline can be more than a metre. Film from a stand,
  bank or ladder if you can.
- **Lens distortion.** Wide-angle phone lenses bend straight lines near the
  edges of the image; positions there are less accurate. Avoid the 0.5× lens.
- **Wrong pitch size = wrong metres.** School pitches are often smaller than
  105 × 68 m. Measure yours.

**Players**
- **Occlusion.** When players overlap, the detector often finds one box for two
  people, and the shirt colour gets mixed. Common in crowded midfield.
- **Far / small players** (only ~20 px tall) are often missed.
- **Players out of shot.** If the camera can't see the whole pitch, lines are
  built from whoever is visible, and the gap can be wrong.
- **Missed players shift the lines.** The rule counts players: if one
  defender is missed, the deepest midfielder becomes a "defender" and the gap
  looks smaller. Check the `defenders`/`midfielders` columns in `frames.csv`.
- **Full-backs pushing on** get counted as midfielders. Read the diagram, not just the number.
- **Feet in the air / sliding** – the box bottom is not exactly on the grass.

**Colours**
- Similar kits (white vs. light grey), strong shadows, sunset light, or a team
  in **green** (use `--no-grass-filter`) confuse the colour step.
- Our goalkeeper's different shirt means they're ignored – that's fine for lines.

**What it doesn't know**
- **Who has the ball.** It flags every big gap, not only gaps *after we lose
  the ball*. The coach decides from the clips. (Ideas for this in `docs/TASKS.md`.)
- Times are approximate for phone videos with variable frame rates.

---

## Filming tips

1. **Tripod or fixed mount**, phone in **landscape**, don't touch it during the half.
2. **As high and as central as possible** (halfway line, top of the stand).
3. Get **all four corners** in shot if you can; otherwise make sure the penalty area corners are visible.
4. 1080p at 30 fps is plenty. Avoid the ultra-wide (0.5×) lens.
5. Start a new video (or note the time) at half time, because the teams swap ends.

---

## All the settings

Run `python scripts/analyze.py --help` for the full list. The most useful:

| Setting | Default | Change it when… |
|---|---|---|
| `--defenders`, `--midfielders` | 4, 4 | you play another formation (e.g. 3 and 5 for 3-5-2) |
| `--threshold` | 15 | you want more/fewer flags |
| `--min-duration` | 0.5 s | short glitches still get flagged (raise it) |
| `--step` | 3 | analysis is too slow (raise) or you want more detail (lower) |
| `--imgsz` | 1280 | far players are missed (try 1920; slower) |
| `--confidence` | 0.3 | too many false boxes (raise) or players missed (lower) |
| `--max-colour-distance` | 60 | our players are labelled grey/unknown (raise) |
| `--save-video` | off | you want the whole annotated match as a video |

---

## How this was made

I came up with the idea and the plan (the steps above) to study my school
team's shape. The code was written with an AI coding assistant (Claude), and
so far it has been tested on a synthetic (cartoon) match and a short
professional match clip. Next: filming and analysing our own school matches.

---

## For developers

```
matchshape/          the code (one file per step, see "How it works")
  pipeline.py        runs one frame through teams → homography → lines
  drawing.py         boxes, lines, pitch diagram
  synthetic.py       draws fake matches with known positions, for tests
scripts/
  extract_frames.py  save sample frames
  calibrate.py       click 4 points → calibration.json
  analyze.py         the main program
  make_demo_images.py  regenerates the README pictures
tests/               pytest tests
docs/TASKS.md        the project broken into small tasks, with next steps
```

Run the tests (they don't need the YOLO download):

```bash
python -m pytest
```

`tests/test_end_to_end.py` builds a 6-second fake video where the gap goes
10 m → 22 m → 10 m and checks that `analyze.py` flags exactly one moment.
It swaps YOLO for a simple test detector, so it checks everything *except*
detection quality. Only real footage can test that.
