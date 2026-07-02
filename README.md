# Golden Ratio Face Analysis

A Python program that measures how closely a face in a photo matches the **golden ratio** (φ ≈ 1.618) and produces a detailed report with an annotated image.

![Example output](example_output.jpg)

## How it works

1. **Face detection** — MediaPipe detects the face in the photo.
2. **Landmark extraction** — 478 landmarks are extracted (468 face points + 10 iris points, including pupil centers).
3. **Ratio calculation** — five classic golden-ratio facial measurements are computed from the landmark distances:

   | # | Ratio | Ideal |
   |---|-------|-------|
   | 1 | Face length / Face width | φ |
   | 2 | Mouth width / Nose width | φ |
   | 3 | Interpupillary distance / Nose width | φ |
   | 4 | Nose tip–Chin / Lips–Chin | φ |
   | 5 | Nose tip–Chin / Pupil–Nose tip | φ |

4. **Scoring** — each ratio's closeness to φ is converted to a percentage:

   ```
   score = min(ratio / φ, φ / ratio) × 100
   ```

   A ratio of exactly 1.618 scores 100%; the score drops symmetrically whether the ratio is above or below φ. The **overall score** is the average of all five.

## Installation

Requires Python 3.9+.

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Or install the packages directly:

```bash
pip install mediapipe opencv-python numpy
```

## Usage

```bash
python golden_ratio.py photo.jpg
```


### Output

Three things are produced:

1. **Console report** — a table with each ratio's value, its match percentage, a progress bar, and an overall verdict:

   ```
   ==================================================================
      GOLDEN RATIO FACE ANALYSIS          (phi = 1.618)
   ==================================================================
    Photo : photo.jpg

    RATIO                                       VALUE    SCORE
   ------------------------------------------------------------------
    Face length / Face width                    1.164    72.0%  #######...
    Mouth width / Nose width                    1.509    93.3%  #########.
    Interpupillary distance / Nose width        1.494    92.4%  #########.
    Nose tip-Chin / Lips-Chin                   1.527    94.4%  #########.
    Nose tip-Chin / Pupil-Nose tip              1.702    95.0%  ##########
   ------------------------------------------------------------------
    OVERALL SCORE: 89.4%  ->  Very high match with the golden ratio.
   ==================================================================
   ```

2. **`photo_analysis.jpg`** — the photo with all measurement lines drawn in color (thick line = numerator, thin line = denominator) plus a summary side panel.
3. **`photo_report.txt`** — the same report saved as a text file.

## MediaPipe compatibility

The script works with **both** MediaPipe APIs and picks the right one automatically:

- **Legacy API** (`mediapipe <= 0.10.14`) — uses `mp.solutions.face_mesh`; models are bundled, nothing to download.
- **New Tasks API** (`mediapipe >= 0.10.15`) — uses `FaceLandmarker`; the model file (~3.7 MB) is downloaded automatically on the first run and cached next to the script. If the download fails (e.g. restricted network), the script prints the URL so you can download it manually.

## Tips for good results

- Use a **frontal, straight-on** photo with even lighting. If the head is turned, the horizontal distances shrink and the ratios shift — the program detects this and prints a warning.
- One face per photo works best (only the first detected face is analyzed).
- The face mesh does not include the hairline, so "face length" is measured from the upper forehead. This makes ratio #1 read systematically a bit low for everyone — it is a known limitation, not a bug.

## Customization

All measurements are data-driven. To add, remove, or change a ratio, edit the `RATIOS` list in `golden_ratio.py`:

```python
RATIOS = [
    ("Face length / Face width",
     ("forehead_top", "chin"), ("cheek_right", "cheek_left")),
    ...
]
```

Each entry is `(name, numerator point pair, denominator point pair)`. Point names are defined in the `POINTS` dictionary, which maps them to MediaPipe landmark indices — a tuple of two indices means their midpoint is used.

## Project structure

```
golden_ratio.py        # the whole program (single file)
requirements.txt       # dependencies
face_landmarker.task   # model file (auto-downloaded, new API only)
```

## Disclaimer

The relationship between the golden ratio and facial beauty is **scientifically disputed**. This program is for fun and educational purposes — it demonstrates face landmark detection and geometric analysis, and its score is a geometric comparison, not a measure of beauty.

## License

Free to use for educational purposes. MediaPipe models are licensed under Apache 2.0 by Google.
