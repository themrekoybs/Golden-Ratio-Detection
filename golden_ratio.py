#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GOLDEN RATIO FACE ANALYSIS
==========================
Measures how closely a face photo matches the golden ratio (phi ~ 1.618).

How it works:
  1. MediaPipe detects the face and extracts 478 landmarks
     (468 face points + 10 iris points, including pupil centers).
  2. Distances used in classic "golden ratio" facial measurements
     are computed.
  3. Each ratio's closeness to phi is converted to a percentage:
         score = min(ratio/phi, phi/ratio) * 100
  4. A detailed report is printed to the console, and an annotated
     image plus a text report are saved next to the photo.

Usage:
    python golden_ratio.py photo.jpg

Installation:
    pip install mediapipe opencv-python numpy

Note: Works with both the legacy MediaPipe API (mp.solutions.face_mesh)
and the new Tasks API (FaceLandmarker). With the new API, the model
file (~3.7 MB) is downloaded automatically on first run.

WARNING: The link between the golden ratio and beauty is scientifically
disputed. This program is for fun/education; it is not a beauty metric.
"""

import os
import sys
import math
import urllib.request
from pathlib import Path

# Silence unnecessary MediaPipe/TensorFlow log messages
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import mediapipe as mp

PHI = (1 + 5 ** 0.5) / 2  # 1.6180339887...

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
MODEL_FILE = Path(__file__).parent / "face_landmarker.task"

# ---------------------------------------------------------------------------
# 1) LANDMARK INDICES
# Point numbers in the MediaPipe face mesh.
# If a tuple is given, the MIDPOINT of the two points is used.
# ---------------------------------------------------------------------------
POINTS = {
    "forehead_top": 10,          # topmost point of the face mesh*
    "chin":         152,         # chin tip
    "cheek_right":  234,         # right edge of the face (cheekbone level)
    "cheek_left":   454,         # left edge of the face
    "mouth_right":  61,          # mouth corners
    "mouth_left":   291,
    "nose_right":   48,          # outer edges of the nostrils (alae)
    "nose_left":    278,
    "nose_tip":     1,           # tip of the nose
    "lip_center":   (13, 14),    # line where the lips meet (stomion)
    "pupil_right":  468,         # right pupil (iris center)
    "pupil_left":   473,         # left pupil
    "pupil_mid":    (468, 473),  # midpoint between the pupils
}
# * Note: the face mesh does not include the hairline; point 10 sits on the
#   upper forehead. As a result, "face length" comes out slightly shorter
#   than the classic measurement, so the face-ratio score reads a bit low
#   for everyone.

# ---------------------------------------------------------------------------
# 2) GOLDEN RATIO MEASUREMENTS
# Each row: (report name, numerator = (pointA, pointB), denominator = (pointC, pointD))
# The ideal value for all of them is taken as phi = 1.618.
# To add or remove a ratio, just edit this list.
# ---------------------------------------------------------------------------
RATIOS = [
    ("Face length / Face width",
     ("forehead_top", "chin"), ("cheek_right", "cheek_left")),

    ("Mouth width / Nose width",
     ("mouth_right", "mouth_left"), ("nose_right", "nose_left")),

    ("Interpupillary distance / Nose width",
     ("pupil_right", "pupil_left"), ("nose_right", "nose_left")),

    ("Nose tip-Chin / Lips-Chin",
     ("nose_tip", "chin"), ("lip_center", "chin")),

    ("Nose tip-Chin / Pupil-Nose tip",
     ("nose_tip", "chin"), ("pupil_mid", "nose_tip")),
]

# Color used for each ratio in the annotated image (BGR)
COLORS = [(80, 200, 80), (60, 60, 230), (255, 160, 40),
          (200, 80, 200), (40, 200, 230)]


# ---------------------------------------------------------------------------
# FACE DETECTION - supports both MediaPipe APIs
# ---------------------------------------------------------------------------
def find_landmarks(rgb):
    """Returns the 478 landmarks of an RGB image as [(x_norm, y_norm), ...]."""
    # a) Legacy API (mediapipe <= 0.10.14): mp.solutions.face_mesh
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=True,           # required for iris points
                min_detection_confidence=0.4) as fm:
            result = fm.process(rgb)
        if not result.multi_face_landmarks:
            return None
        return [(n.x, n.y) for n in result.multi_face_landmarks[0].landmark]

    # b) New Tasks API (mediapipe >= 0.10.15): FaceLandmarker
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    # Download the model if it is missing or corrupt (e.g. partial download)
    if not MODEL_FILE.exists() or MODEL_FILE.stat().st_size < 1_000_000:
        print("Downloading model file (about 3.7 MB, one time only)...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
            if MODEL_FILE.stat().st_size < 1_000_000:
                raise IOError("downloaded file looks incomplete")
        except Exception as err:
            MODEL_FILE.unlink(missing_ok=True)
            sys.exit(f"Could not download the model ({err}).\n"
                     f"You can download it manually and place it next to "
                     f"the script:\n{MODEL_URL}")

    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_FILE)),
        num_faces=1, min_face_detection_confidence=0.4)
    with vision.FaceLandmarker.create_from_options(options) as det:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = det.detect(mp_img)
    if not result.face_landmarks:
        return None
    return [(n.x, n.y) for n in result.face_landmarks[0]]


# ---------------------------------------------------------------------------
# GEOMETRY HELPERS
# ---------------------------------------------------------------------------
def coordinates(landmarks, w, h):
    """Converts every name in the POINTS dict to pixel coordinates."""
    def pixel(spec):
        if isinstance(spec, tuple):                       # midpoint
            (x1, y1), (x2, y2) = landmarks[spec[0]], landmarks[spec[1]]
            return ((x1 + x2) / 2 * w, (y1 + y2) / 2 * h)
        x, y = landmarks[spec]
        return (x * w, y * h)
    return {name: pixel(s) for name, s in POINTS.items()}


def score_percent(ratio):
    """Closeness to phi: exactly phi = 100%, decreasing symmetrically."""
    return min(ratio / PHI, PHI / ratio) * 100


def analyze(C):
    """Computes all ratios; returns the result list and the overall score."""
    results = []
    for name, (a, b), (c, d) in RATIOS:
        numerator = math.dist(C[a], C[b])
        denominator = math.dist(C[c], C[d])
        ratio = numerator / denominator
        results.append({"name": name, "ratio": ratio,
                        "score": score_percent(ratio),
                        "lines": [(C[a], C[b]), (C[c], C[d])]})
    overall = sum(r["score"] for r in results) / len(results)
    return results, overall


def is_frontal(C):
    """Is the face looking at the camera? Compares nose-to-cheek distances."""
    right = math.dist(C["nose_tip"], C["cheek_right"])
    left = math.dist(C["nose_tip"], C["cheek_left"])
    return min(right, left) / max(right, left) > 0.80   # >20% diff = turned


def verdict(overall):
    if overall >= 95: return "Almost perfect match with the golden ratio!"
    if overall >= 88: return "Very high match with the golden ratio."
    if overall >= 80: return "High match with the golden ratio."
    if overall >= 70: return "Moderate match with the golden ratio."
    return "Low match with the golden ratio - which is perfectly normal :)"


# ---------------------------------------------------------------------------
# REPORT (console + txt)
# ---------------------------------------------------------------------------
def report_text(filename, results, overall, frontal_warning):
    line = "-" * 66
    rows = [
        "=" * 66,
        f"   GOLDEN RATIO FACE ANALYSIS          (phi = {PHI:.3f})",
        "=" * 66,
        f" Photo : {filename}",
        "",
        f" {'RATIO':<42}{'VALUE':>7}{'SCORE':>9}",
        line,
    ]
    for r in results:
        bar = "#" * round(r["score"] / 10) + "." * (10 - round(r["score"] / 10))
        rows.append(f" {r['name']:<42}{r['ratio']:>7.3f}   {r['score']:>5.1f}%  {bar}")
    rows += [
        line,
        f" OVERALL SCORE: {overall:.1f}%  ->  {verdict(overall)}",
        "=" * 66,
    ]
    if frontal_warning:
        rows.append(" WARNING: The face does not seem to be fully frontal;")
        rows.append("          results may be misleading. Try a straight-on photo.")
    rows.append(" Note: the golden ratio is not a scientific measure of beauty;")
    rows.append("       this score is only a geometric comparison.")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# VISUAL OUTPUT - measurement lines + summary side panel
# ---------------------------------------------------------------------------
def create_image(img, results, overall, path):
    h, w = img.shape[:2]
    # Upscale small photos so the annotations stay crisp
    if h < 700:
        scale = 700 / h
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        for r in results:
            r["lines"] = [tuple(tuple(v * scale for v in point)
                          for point in l) for l in r["lines"]]

    panel_w = 560
    canvas = np.full((h, w + panel_w, 3), 248, np.uint8)
    canvas[:, :w] = img

    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        shift = (i - 2) * 3            # separate overlapping lines slightly
        for thickness, (p, q) in zip((3, 1), r["lines"]):  # numerator thick, denominator thin
            p = (int(p[0] + shift), int(p[1]))
            q = (int(q[0] + shift), int(q[1]))
            cv2.line(canvas, p, q, color, thickness, cv2.LINE_AA)
            for n in (p, q):
                cv2.circle(canvas, n, 4, color, -1, cv2.LINE_AA)

    # ---- side panel ----
    F, x = cv2.FONT_HERSHEY_SIMPLEX, w + 25
    cv2.putText(canvas, "GOLDEN RATIO ANALYSIS", (x, 45), F, 0.85, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Overall score: {overall:.1f}%", (x, 90), F, 0.8, (0, 130, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"(ideal ratio phi = {PHI:.3f})", (x, 120), F, 0.5, (110, 110, 110), 1, cv2.LINE_AA)

    y = 165
    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        cv2.rectangle(canvas, (x, y - 14), (x + 16, y + 2), color, -1)
        cv2.putText(canvas, r["name"], (x + 26, y), F, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"ratio {r['ratio']:.3f}  ->  {r['score']:.1f}%",
                    (x + 26, y + 24), F, 0.55, color, 2, cv2.LINE_AA)
        y += 62

    cv2.putText(canvas, "Thick line: numerator / Thin line: denominator", (x, h - 40), F, 0.45, (110, 110, 110), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Not a scientific measure of beauty.", (x, h - 18), F, 0.45, (110, 110, 110), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


# ---------------------------------------------------------------------------
# MAIN FLOW
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python golden_ratio.py <photo.jpg>")

    file = Path(sys.argv[1])
    img = cv2.imread(str(file))
    if img is None:
        sys.exit(f"Could not read '{file}'. Check the file path and format.")

    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    landmarks = find_landmarks(rgb)
    if landmarks is None:
        sys.exit("No face found in the photo. Try one where the face is "
                 "clear, well lit and looking at the camera.")

    h, w = img.shape[:2]
    C = coordinates(landmarks, w, h)
    results, overall = analyze(C)

    report = report_text(file.name, results, overall, not is_frontal(C))
    print("\n" + report + "\n")

    report_path = file.with_name(file.stem + "_report.txt")
    report_path.write_text(report, encoding="utf-8")

    image_path = file.with_name(file.stem + "_analysis.jpg")
    create_image(img, results, overall, image_path)

    print(f"Saved: {image_path.name}  and  {report_path.name}")


if __name__ == "__main__":
    main()
