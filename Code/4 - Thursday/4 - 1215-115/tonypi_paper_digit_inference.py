#!/usr/bin/env python3
# coding: utf-8
"""
TonyPi handwritten digit follower for !!!!!dark ink on white paper!!!!!!!!!

Uses the MNIST CNN exported from solving-mnist-using-pytorch.ipynb:
    python3 tonypi_paper_digit_inference.py --target-digit 4 (or 5)

The target digit defaults to 4 and can be changed with --target-digit.
"""

import argparse
import collections
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("QT_X11_NO_MITSHM", "1")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_V4L2", "1")

import cv2
import numpy as np


MODEL_SIZE = (28, 28)
WINDOW_TITLE = "TonyPi Paper Digit Follower"


@dataclass
class Candidate:
    bbox: Tuple[int, int, int, int]
    digit: int
    confidence: float
    target_confidence: float
    probs: Sequence[float]
    model_input: np.ndarray


class DetectionVoter:
    def __init__(self, window: int, min_votes: int) -> None:
        self._found = collections.deque(maxlen=window)
        self._position = collections.deque(maxlen=window)
        self._min_votes = min_votes

    def update(self, found: bool, position: Optional[str]) -> Tuple[bool, Optional[str]]:
        self._found.append(found)
        self._position.append(position)
        if sum(self._found) < self._min_votes:
            return False, None

        counts = {}
        for was_found, pos in zip(self._found, self._position):
            if was_found and pos is not None:
                counts[pos] = counts.get(pos, 0) + 1
        if not counts:
            return False, None
        return True, max(counts, key=counts.get)


class TonyPiController:
    def __init__(self) -> None:
        self._agc = None
        try:
            import hiwonder.ActionGroupControl as AGC  # type: ignore
            self._agc = AGC
            print("[TonyPi] ActionGroupControl loaded.")
        except Exception:
            print("[TonyPi] ActionGroupControl unavailable; simulation mode.")

    def run_action(self, name: str) -> None:
        if self._agc is None:
            print("[SIM]", name)
        else:
            self._agc.runActionGroup(name)

    def stop(self) -> None:
        self.run_action("stand")


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera index {}".format(index))

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    time.sleep(0.5)
    for _ in range(20):
        cap.grab()
    return cap


def resolve_model_path(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return explicit

    here = Path(__file__).resolve().parent
    for name in ("mnist-cnn-robust.onnx", "mnist-cnn.onnx"):
        path = here / name
        if path.exists():
            return path
    return here / "mnist-cnn.onnx"


def load_onnx_model(path: Path) -> cv2.dnn_Net:
    if not path.exists():
        raise FileNotFoundError(
            "ONNX model not found: {}\nCopy mnist-cnn.onnx beside this script or pass --model.".format(path)
        )
    return cv2.dnn.readNetFromONNX(str(path))


def softmax(logits: np.ndarray) -> np.ndarray:
    row = logits.reshape(1, -1)[0].astype(np.float32)
    exps = np.exp(row - np.max(row))
    return exps / np.sum(exps)


def find_paper_roi(frame: np.ndarray, min_area_fraction: float) -> Tuple[Tuple[int, int, int, int], bool]:
    """Find the largest white, low-saturation region."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 0, 120], dtype=np.uint8)
    upper = np.array([180, 90, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (0, 0, w, h), False

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < (w * h * min_area_fraction):
        return (0, 0, w, h), False

    x, y, bw, bh = cv2.boundingRect(contour)
    pad = 6
    x = max(0, x - pad)
    y = max(0, y - pad)
    x2 = min(w, x + bw + 2 * pad)
    y2 = min(h, y + bh + 2 * pad)
    return (x, y, x2 - x, y2 - y), True


def build_ink_mask(paper_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(paper_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 41, 13,
    )
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # The intersection rejects much of the paper texture and camera noise.
    intersection = cv2.bitwise_and(adaptive, otsu)
    union = cv2.bitwise_or(adaptive, otsu)
    mask = intersection
    if cv2.countNonZero(mask) < max(20, int(0.20 * cv2.countNonZero(union))):
        mask = union

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    return enhanced, mask


def merge_nearby_rects(rects: List[Tuple[int, int, int, int]], width: int) -> List[Tuple[int, int, int, int]]:
    if not rects:
        return []

    gap = max(8, int(width * 0.035))
    groups = [[rects[0]]]
    for rect in rects[1:]:
        x, y, w, h = rect
        group = groups[-1]
        prev_right = max(gx + gw for gx, _, gw, _ in group)
        prev_top = min(gy for _, gy, _, _ in group)
        prev_bottom = max(gy + gh for _, gy, _, gh in group)
        vertical_overlap = min(y + h, prev_bottom) - max(y, prev_top)
        if x - prev_right <= gap and vertical_overlap > -gap:
            group.append(rect)
        else:
            groups.append([rect])

    merged = []
    for group in groups:
        x1 = min(x for x, _, _, _ in group)
        y1 = min(y for _, y, _, _ in group)
        x2 = max(x + w for x, _, w, _ in group)
        y2 = max(y + h for _, y, _, h in group)
        merged.append((x1, y1, x2 - x1, y2 - y1))
    return merged


def find_ink_candidates(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    h, w = mask.shape[:2]
    area = h * w
    min_area = max(35, int(area * 0.0005))
    max_area = int(area * 0.45)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        rects.append((x, y, bw, bh))

    rects.sort(key=lambda r: r[0])
    candidates = []
    for x, y, bw, bh in merge_nearby_rects(rects, w):
        pad = 5
        x = max(0, x - pad)
        y = max(0, y - pad)
        x2 = min(w, x + bw + 2 * pad)
        y2 = min(h, y + bh + 2 * pad)
        bw = x2 - x
        bh = y2 - y
        box_area = bw * bh
        aspect = bw / float(max(1, bh))
        fill = cv2.countNonZero(mask[y:y2, x:x2]) / float(max(1, box_area))

        if box_area < min_area or box_area > max_area:
            continue
        if bh < 14 or bw < 8:
            continue
        if not (0.20 <= aspect <= 2.2):
            continue
        if not (0.015 <= fill <= 0.80):
            continue
        candidates.append((x, y, bw, bh))
    return candidates


def center_on_mnist_canvas(ink: np.ndarray, canvas: int = 28, inner: int = 20) -> np.ndarray:
    ys, xs = np.where(ink > max(15, int(0.12 * int(ink.max()))))
    if len(xs) == 0:
        return np.zeros((canvas, canvas), dtype=np.uint8)

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    crop = ink[y1:y2 + 1, x1:x2 + 1]
    ch, cw = crop.shape[:2]
    scale = inner / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    out = np.zeros((canvas, canvas), dtype=np.uint8)
    moments = cv2.moments(resized, binaryImage=False)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx = nw / 2.0
        cy = nh / 2.0

    x0 = int(round(canvas / 2.0 - cx))
    y0 = int(round(canvas / 2.0 - cy))
    x0 = max(0, min(canvas - nw, x0))
    y0 = max(0, min(canvas - nh, y0))
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def make_model_input(
    enhanced_gray: np.ndarray,
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    inner_size: int = 20,
) -> np.ndarray:
    x, y, w, h = bbox
    gray_crop = enhanced_gray[y:y + h, x:x + w]
    mask_crop = mask[y:y + h, x:x + w]

    paper_level = float(np.percentile(gray_crop[mask_crop == 0], 85)) if np.any(mask_crop == 0) else 255.0
    ink = np.clip(paper_level - gray_crop.astype(np.float32), 0, 255).astype(np.uint8)
    ink[mask_crop == 0] = 0

    max_value = int(ink.max())
    if max_value > 0:
        ink = cv2.convertScaleAbs(ink, alpha=255.0 / max_value)
    return center_on_mnist_canvas(ink, inner=inner_size)


def make_model_input_variants(
    enhanced_gray: np.ndarray,
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> List[np.ndarray]:
    """Build several MNIST crops so one fragile threshold does not decide."""
    x, y, w, h = bbox
    variants = [
        make_model_input(enhanced_gray, mask, bbox, inner_size=20),
        make_model_input(enhanced_gray, mask, bbox, inner_size=22),
    ]

    thick_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thick_mask = cv2.dilate(mask, thick_kernel, iterations=1)
    variants.append(make_model_input(enhanced_gray, thick_mask, bbox, inner_size=20))

    # Slightly larger crop helps digit 4 when the vertical stroke is close to the
    # detected bbox edge or the crossbar is split by a paper shadow.
    pad = max(4, int(0.12 * max(w, h)))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(mask.shape[1], x + w + pad)
    y2 = min(mask.shape[0], y + h + pad)
    variants.append(make_model_input(enhanced_gray, thick_mask, (x1, y1, x2 - x1, y2 - y1), inner_size=20))

    return variants


def classify_digit(net: cv2.dnn_Net, image28: np.ndarray) -> Tuple[int, float, np.ndarray]:
    blob = cv2.dnn.blobFromImage(
        image28,
        scalefactor=1.0 / 127.5,
        size=MODEL_SIZE,
        mean=127.5,
        swapRB=False,
        crop=False,
    )
    net.setInput(blob)
    probs = softmax(net.forward())
    digit = int(np.argmax(probs))
    return digit, float(probs[digit]), probs


def classify_best_variant(
    net: cv2.dnn_Net,
    variants: Sequence[np.ndarray],
    target_digit: int,
) -> Tuple[int, float, float, np.ndarray, np.ndarray]:
    best_digit = 0
    best_confidence = 0.0
    best_target_confidence = -1.0
    best_probs = np.zeros(10, dtype=np.float32)
    best_image = variants[0]

    for image in variants:
        digit, confidence, probs = classify_digit(net, image)
        target_confidence = float(probs[target_digit]) if target_digit < len(probs) else 0.0
        if target_confidence > best_target_confidence:
            best_digit = digit
            best_confidence = confidence
            best_target_confidence = target_confidence
            best_probs = probs
            best_image = image

    return best_digit, best_confidence, best_target_confidence, best_probs, best_image


def detect_digits(
    net: cv2.dnn_Net,
    frame: np.ndarray,
    min_confidence: float,
    target_digit: int,
    paper_min_area: float,
) -> Tuple[Optional[Candidate], List[Candidate], Tuple[int, int, int, int], bool, np.ndarray]:
    paper_box, paper_found = find_paper_roi(frame, paper_min_area)
    px, py, pw, ph = paper_box
    paper = frame[py:py + ph, px:px + pw]
    enhanced, mask = build_ink_mask(paper)

    candidates = []
    for bbox in find_ink_candidates(mask):
        variants = make_model_input_variants(enhanced, mask, bbox)
        digit, confidence, target_confidence, probs, image28 = classify_best_variant(
            net, variants, target_digit
        )
        bx, by, bw, bh = bbox
        full_bbox = (px + bx, py + by, bw, bh)
        candidates.append(Candidate(full_bbox, digit, confidence, target_confidence, probs, image28))

    target_candidates = [
        c for c in candidates
        if c.target_confidence >= min_confidence
    ]
    best = max(target_candidates, key=lambda c: c.target_confidence, default=None)
    return best, candidates, paper_box, paper_found, mask


def target_position(candidate: Candidate, frame_width: int, center_fraction: float) -> str:
    x, _, w, _ = candidate.bbox
    center_x = x + w / 2.0
    left_limit = frame_width * (0.5 - center_fraction / 2.0)
    right_limit = frame_width * (0.5 + center_fraction / 2.0)
    if center_x < left_limit:
        return "left"
    if center_x > right_limit:
        return "right"
    return "centre"


def has_reached_target(candidate: Candidate, frame_shape: Tuple[int, int, int], height_fraction: float) -> bool:
    _, _, _, h = candidate.bbox
    frame_h = frame_shape[0]
    return (h / float(max(1, frame_h))) >= height_fraction


def draw_hud(
    frame: np.ndarray,
    target_digit: int,
    best: Optional[Candidate],
    candidates: Sequence[Candidate],
    paper_box: Tuple[int, int, int, int],
    paper_found: bool,
    action_text: str,
    min_confidence: float,
) -> None:
    px, py, pw, ph = paper_box
    paper_color = (255, 220, 0) if paper_found else (120, 120, 120)
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), paper_color, 2)

    for candidate in candidates:
        x, y, w, h = candidate.bbox
        is_target = (
            candidate.target_confidence >= min_confidence and
            best is not None and candidate.bbox == best.bbox
        )
        color = (0, 255, 80) if is_target else (80, 160, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if is_target else 2)
        label = "{} {:.2f}".format(candidate.digit, candidate.confidence)
        if candidate.digit != target_digit:
            label = "{} {:.2f} T{} {:.2f}".format(
                candidate.digit, candidate.confidence, target_digit, candidate.target_confidence
            )
        cv2.putText(frame, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    if best is None:
        status = "Target {} not found".format(target_digit)
        status_color = (60, 60, 255)
    else:
        x, _, w, h = best.bbox
        status = "Target {} found target_conf={:.2f} top={}({:.2f}) x={} h={}".format(
            target_digit, best.target_confidence, best.digit, best.confidence, int(x + w / 2), h
        )
        status_color = (0, 255, 80)

    cv2.putText(frame, status, (10, frame.shape[0] - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    cv2.putText(frame, action_text, (10, frame.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 140, 0), 2)


def run(args: argparse.Namespace) -> None:
    if args.target_digit < 0 or args.target_digit > 9:
        raise ValueError("--target-digit must be 0 through 9")

    model_path = resolve_model_path(args.model)
    net = load_onnx_model(model_path)
    controller = TonyPiController()
    cap = open_camera(args.camera_index)
    voter = DetectionVoter(args.vote_window, args.vote_min)

    if not args.no_display:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.namedWindow("Ink Mask", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Model Input", cv2.WINDOW_NORMAL)

    print("[model] {}".format(model_path))
    print("[target] digit {}".format(args.target_digit))
    print("Press q to quit, s to stand/stop, d to save a debug frame.")

    action_text = "Waiting"
    last_action_time = 0.0
    last_model_input = np.zeros(MODEL_SIZE, dtype=np.uint8)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame capture failed.")
                break

            best, candidates, paper_box, paper_found, mask = detect_digits(
                net, frame, args.min_confidence, args.target_digit, args.paper_min_area
            )

            if best is not None:
                last_model_input = best.model_input
                position = target_position(best, frame.shape[1], args.center_fraction)
                reached = has_reached_target(best, frame.shape, args.reached_height_fraction)
            else:
                position = None
                reached = False

            stable_found, stable_position = voter.update(best is not None, position)
            now = time.time()

            if reached:
                action_text = "Reached digit {}; stand".format(args.target_digit)
                if now - last_action_time >= args.action_cooldown:
                    last_action_time = now
                    controller.stop()
            elif stable_found and stable_position is not None and now - last_action_time >= args.action_cooldown:
                last_action_time = now
                if stable_position == "left":
                    action = args.action_left
                    action_text = "Target left; {}".format(action)
                elif stable_position == "right":
                    action = args.action_right
                    action_text = "Target right; {}".format(action)
                else:
                    action = args.action_forward
                    action_text = "Target centered; {}".format(action)
                print("[action]", action_text)
                controller.run_action(action)
            elif best is None:
                action_text = "Searching for digit {}".format(args.target_digit)

            if not args.no_display:
                draw_hud(
                    frame, args.target_digit, best, candidates, paper_box,
                    paper_found, action_text, args.min_confidence,
                )
                cv2.imshow(WINDOW_TITLE, frame)
                cv2.imshow("Ink Mask", mask)
                cv2.imshow("Model Input", last_model_input)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    controller.stop()
                    action_text = "Stopped"
                if key == ord("d"):
                    out_dir = Path(__file__).resolve().parent / "debug_captures"
                    out_dir.mkdir(exist_ok=True)
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(out_dir / "frame_{}.png".format(stamp)), frame)
                    cv2.imwrite(str(out_dir / "mask_{}.png".format(stamp)), mask)
                    cv2.imwrite(str(out_dir / "model_{}.png".format(stamp)), last_model_input)
                    print("[debug] saved capture {}".format(stamp))
            elif now - last_action_time > max(2.0, args.action_cooldown):
                time.sleep(0.02)
    finally:
        cap.release()
        controller.stop()
        if not args.no_display:
            cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Follow a configurable handwritten MNIST digit on white paper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target-digit", type=int, default=4, help="Digit to chase, 0 through 9.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV windows.")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
