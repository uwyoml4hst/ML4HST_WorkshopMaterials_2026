#!/usr/bin/env python3
# coding: utf-8
# ── Display fix (must be before any cv2 import) ──────────────────────────────
import os
os.environ["QT_QPA_PLATFORM"]              = "xcb"
os.environ["QT_X11_NO_MITSHM"]            = "1"
os.environ.setdefault("DISPLAY", ":0")
os.environ["OPENCV_VIDEOIO_PRIORITY_V4L2"] = "1"
# ─────────────────────────────────────────────────────────────────────────────
"""
SpiderPi 5 – CNN Gesture Inference  (cv2.dnn backend – zero extra installs)
=============================================================================
Loads the ONNX model exported by gesture_cnn_train.ipynb and continuously
classifies hand gestures from the camera, triggering SpiderPi 5 actions
when a stable, high-confidence gesture is detected.

Runtime requirements on the SpiderPi 5:
    opencv-python  ← already installed (used for the camera)
    numpy          ← already installed as an OpenCV dependency
    NO onnxruntime, NO PyTorch needed.

Inference is handled by cv2.dnn.readNetFromONNX(), which is part of every
OpenCV 4.x build and runs the CNN in optimised C++ on the CPU.

Files required (copy from your PC after training):
    gesture_cnn.onnx       – exported ONNX model
    gesture_labels.json    – {index: label} mapping saved during training

Usage:
    python spiderpi5_inference.py
    python spiderpi5_inference.py --model /path/to/gesture_cnn.onnx
    python spiderpi5_inference.py --model gesture_cnn.onnx --labels gesture_labels.json
"""

import argparse
import importlib
import importlib.util
import json
import sys
import time
import threading

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# Configuration  – must match gesture_cnn_train.ipynb exactly
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH  = "gesture_cnn.onnx"
DEFAULT_LABELS_PATH = "gesture_labels.json"
CAMERA_ID           = 0
MODEL_SIZE          = (96, 96)   # (width, height) – same as MODEL_SIZE in notebook

GESTURE_ACTIONS = {
    "gun":       "back_flutter",
    "wave":      "stand_low",
    "ok":        "back_high",
    "thumbs_up": "go_forward_low_slow",
    # "no_hand" is intentionally absent – detected but no action fires
}

STABLE_FRAMES        = 7     # consecutive frames with the same gesture before firing
CONFIDENCE_THRESHOLD = 0.70  # minimum softmax probability – raise if false triggers occur
ACTION_COOLDOWN_SEC  = 5.0   # seconds before the same action can fire again

# ---------------------------------------------------------------------------
# Action backend – SpiderPi 5 paths first, SpiderPi 4 as fallback
# ---------------------------------------------------------------------------
ACTION_MODULE_CALLS = []
ACTION_GROUP_DIR    = None
ACTION_STATE_LOCK   = threading.Lock()
ACTION_IS_RUNNING   = False
ACTION_LAST_OK      = None
ACTION_LAST_MSG     = ""


def _add_if_dir(path):
    if os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)


def _discover_module_callables():
    module_paths = [
        # SpiderPi 5 candidates
        "/home/pi/spiderpi5/spiderpi_sdk/common_sdk/build/lib/common/action_group_controller.py",
        "/home/pi/spiderpi5/spiderpi_sdk/common_sdk/common/action_group_controller.py",
        "/home/pi/SpiderPi5/spiderpi_sdk/common_sdk/build/lib/common/action_group_controller.py",
        "/home/pi/SpiderPi5/spiderpi_sdk/common_sdk/common/action_group_controller.py",
        # SpiderPi 4 fallback
        "/home/pi/spiderpi/spiderpi_sdk/common_sdk/build/lib/common/action_group_controller.py",
        "/home/pi/spiderpi/spiderpi_sdk/common_sdk/common/action_group_controller.py",
    ]

    for base in ["/home/pi/spiderpi5", "/home/pi/SpiderPi5", "/home/pi/spiderpi"]:
        _add_if_dir(base)

    board_obj = None
    for sdk_module in [
        "spiderpi5_sdk.common_sdk.common.ros_robot_controller_sdk",
        "spiderpi_sdk.common_sdk.common.ros_robot_controller_sdk",
    ]:
        try:
            mod = importlib.import_module(sdk_module)
            board_obj = mod.Board()
            print(f"[INFO] Board loaded via {sdk_module}")
            break
        except Exception:
            continue
    if board_obj is None:
        print("[WARN] Board SDK not found – controller will be constructed without it.")

    wrappers = []
    for module_file in module_paths:
        if not os.path.isfile(module_file):
            continue
        try:
            spec = importlib.util.spec_from_file_location("agc_module", module_file)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as e:
            print(f"[WARN] Could not load {module_file}: {e!r}")
            continue

        cls = getattr(mod, "ActionGroupController", None)
        if cls is None:
            continue

        instance = None
        for ctor_args in ((board_obj,), ()) if board_obj else ((),):
            try:
                instance = cls(*ctor_args)
                break
            except Exception:
                continue
        if instance is None:
            continue

        for fn_name in ("run_action_group", "run_action"):
            m = getattr(instance, fn_name, None)
            if callable(m):
                wrappers.append((module_file, f"ActionGroupController.{fn_name}", m))

        if wrappers:
            break

    return wrappers


def _load_action_group_control():
    global ACTION_GROUP_DIR, ACTION_MODULE_CALLS
    for p in [
        "/home/pi/spiderpi5/action_groups",
        "/home/pi/SpiderPi5/action_groups",
        "/home/pi/spiderpi5/ActionGroups",
        "/home/pi/SpiderPi5/ActionGroups",
        "/home/pi/spiderpi/action_groups",
        "/home/pi/spiderpi/ActionGroups",
        "/home/pi/SpiderPi/action_groups",
        "/home/pi/SpiderPi/ActionGroups",
        "/home/pi/TonyPi/ActionGroups",
    ]:
        if os.path.isdir(p):
            ACTION_GROUP_DIR = p
            print(f"[INFO] Action group directory: {ACTION_GROUP_DIR}")
            break
    if ACTION_GROUP_DIR is None:
        print("[WARN] No action group directory found.")

    ACTION_MODULE_CALLS = _discover_module_callables()
    if ACTION_MODULE_CALLS:
        print(f"[INFO] Action backend ready ({len(ACTION_MODULE_CALLS)} callables).")
        for i, (src, fn_name, _) in enumerate(ACTION_MODULE_CALLS[:4], 1):
            print(f"[INFO]   {i}: {src} :: {fn_name}")
    else:
        print("[WARN] No action backend – detection runs but robot cannot move.")


def _build_action_targets(action_name):
    targets = [action_name]
    if ACTION_GROUP_DIR:
        no_ext   = os.path.join(ACTION_GROUP_DIR, action_name)
        with_ext = os.path.join(ACTION_GROUP_DIR, f"{action_name}.d6a")
        if os.path.isfile(no_ext):
            targets.append(no_ext)
        if os.path.isfile(with_ext):
            targets.append(with_ext)
    return targets


def action_backend_ready():
    return len(ACTION_MODULE_CALLS) > 0


def _set_action_state(running=None, ok=None, msg=None):
    global ACTION_IS_RUNNING, ACTION_LAST_OK, ACTION_LAST_MSG
    with ACTION_STATE_LOCK:
        if running is not None:
            ACTION_IS_RUNNING = running
        if ok is not None:
            ACTION_LAST_OK = ok
        if msg is not None:
            ACTION_LAST_MSG = msg


def _get_action_state():
    with ACTION_STATE_LOCK:
        return ACTION_IS_RUNNING, ACTION_LAST_OK, ACTION_LAST_MSG


def run_action_once(action_name):
    if not ACTION_MODULE_CALLS:
        return False, "No action backend loaded."
    targets   = _build_action_targets(action_name)
    first_err = ""
    for src, fn_name, fn in ACTION_MODULE_CALLS:
        for t in targets:
            for args in ((t,), (t, 1), (t, False), (t, 1, False)):
                try:
                    fn(*args)
                    return True, f"{src}::{fn_name}"
                except TypeError:
                    continue
                except Exception as exc:
                    if not first_err:
                        first_err = f"{src}::{fn_name}: {exc!r}"
    return False, first_err or "All callable attempts failed."


def _run_action_threaded(action_name):
    _set_action_state(running=True, ok=None, msg=f"Running {action_name}")
    ok, msg = run_action_once(action_name)
    if ok:
        _set_action_state(running=False, ok=True, msg="Action sent")
        print(f"[OK] {msg}")
    else:
        _set_action_state(running=False, ok=False, msg=f"Action failed: {msg}")
        print(f"[ERROR] {msg}")


# ---------------------------------------------------------------------------
# ONNX model loading – uses cv2.dnn (built into OpenCV, no extra installs)
# ---------------------------------------------------------------------------
def load_model_and_labels(model_path, labels_path):
    """
    Load the gesture model with cv2.dnn.readNetFromONNX() and the label map.
    cv2.dnn is part of every OpenCV 4.x build – nothing extra to install.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}\n"
            "Train the model with gesture_cnn_train.ipynb on your PC, then:\n"
            "  scp gesture_cnn.onnx gesture_labels.json pi@<spiderpi5_ip>:~/"
        )
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}\n"
            "gesture_labels.json is created automatically during ONNX export."
        )

    net = cv2.dnn.readNetFromONNX(model_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with open(labels_path) as f:
        raw = json.load(f)
    id_to_label = {int(k): v for k, v in raw.items()}

    print(f"[INFO] ONNX model loaded via cv2.dnn: {model_path}  "
          f"({os.path.getsize(model_path) / 1024:.1f} KB)")
    print(f"[INFO] Labels: {id_to_label}")
    print(f"[INFO] OpenCV version: {cv2.__version__}")
    return net, id_to_label


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _frame_to_blob(gray: np.ndarray) -> np.ndarray:
    """
    Grayscale uint8 → normalised blob (1, 1, 96, 96).

    Order must match val_transform in gesture_cnn_train.ipynb exactly:
      1. Resize to MODEL_SIZE          ← must come BEFORE equalizeHist
      2. equalizeHist on the small img ← same scale the model was trained on
      3. Normalize (pixel-127.5)/127.5 ← maps [0,255] to [-1,1]
    Swapping steps 1 and 2 produces different pixel distributions and causes
    the model to default to its dominant training class.
    """
    gray_small = cv2.resize(gray, MODEL_SIZE, interpolation=cv2.INTER_AREA)
    gray_small = cv2.equalizeHist(gray_small)
    return cv2.dnn.blobFromImage(
        gray_small,
        scalefactor = 1.0 / 127.5,
        size        = MODEL_SIZE,   # already the right size – no resize happens
        mean        = (127.5,),
        swapRB      = False,
        crop        = False,
    )


def predict_gesture(net, id_to_label, frame):
    """
    Returns (label_str, confidence) for the most likely gesture in `frame`.

    Uses test-time augmentation (TTA): runs the frame and its horizontal
    mirror through the network and averages the softmax probabilities.
    This halves false predictions caused by slight hand-orientation shifts.

    Preprocessing matches val_transform in gesture_cnn_train.ipynb:
      BGR → Gray → equalizeHist → (pixel-127.5)/127.5 → range [-1,1]
    """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_flip = cv2.flip(gray, 1)                    # horizontal mirror

    probs_sum = np.zeros(len(id_to_label), dtype=np.float32)
    for g in (gray, gray_flip):
        net.setInput(_frame_to_blob(g))
        probs_sum += _softmax(net.forward()[0])

    probs_sum /= 2.0                                 # average
    idx = int(np.argmax(probs_sum))
    return id_to_label.get(idx, "unknown"), float(probs_sum[idx])


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
def _open_camera(camera_id: int) -> cv2.VideoCapture:
    """
    Open the camera with warm-up to avoid the black-frame issue on Raspberry Pi.

    Root cause: the V4L2 driver buffers frames before auto-exposure stabilises,
    so the first ~0.5 s are completely black.

    Fix: prefer V4L2 backend, minimise buffer, flush initial dark frames.
    """
    WARMUP_FRAMES = 30

    cap = None
    for backend, label in ((cv2.CAP_V4L2, "V4L2"), (cv2.CAP_ANY, "default")):
        c = cv2.VideoCapture(camera_id, backend)
        if c.isOpened():
            cap = c
            print(f"[INFO] Camera {camera_id} opened with {label} backend.")
            break
        c.release()

    if cap is None or not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {camera_id}.\n"
            "Try changing CAMERA_ID at the top of this file."
        )

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"[INFO] Warming up camera (flushing {WARMUP_FRAMES} frames)…", end=" ", flush=True)
    time.sleep(0.3)
    for _ in range(WARMUP_FRAMES):
        cap.read()
    print("done.")

    return cap


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------
def run_inference(model_path, labels_path):
    net, id_to_label = load_model_and_labels(model_path, labels_path)
    _load_action_group_control()

    cap = _open_camera(CAMERA_ID)

    action_thread     = None
    stable_label      = None
    stable_count      = 0
    last_trigger_time = 0.0
    status_text       = "[READY] Waiting for gesture..."

    if not action_backend_ready():
        print("[WARN] Action backend unavailable – detection runs, robot cannot move.")

    print("[INFO] Inference started. Press  q  or  ESC  to quit.")

    WIN = "SpiderPi 5 - CNN Gesture Inference"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 640, 480)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Ensure a contiguous BGR frame
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            frame = frame.copy()

            pred_label, conf = predict_gesture(net, id_to_label, frame)

            if pred_label == stable_label:
                stable_count += 1
            else:
                stable_label = pred_label
                stable_count = 1

            is_running, last_ok, last_msg = _get_action_state()
            if not is_running and last_ok is False and last_msg:
                status_text = f"[ERROR] {last_msg}"
            elif not is_running and last_ok is True:
                status_text = f"[OK] {last_msg}"

            ready = (
                stable_label in GESTURE_ACTIONS
                and stable_count >= STABLE_FRAMES
                and conf >= CONFIDENCE_THRESHOLD
            )

            if ready and (time.time() - last_trigger_time) > ACTION_COOLDOWN_SEC:
                action_name = GESTURE_ACTIONS[stable_label]
                if not action_backend_ready():
                    status_text = "[WARN] Action backend missing; cannot trigger."
                else:
                    is_running, last_ok, last_msg = _get_action_state()
                    if (action_thread is None or not action_thread.is_alive()) and not is_running:
                        status_text = f"[ACTION] {stable_label} -> {action_name}"
                        print(status_text)
                        action_thread = threading.Thread(
                            target=_run_action_threaded, args=(action_name,), daemon=True)
                        action_thread.start()
                        last_trigger_time = time.time()
                    else:
                        status_text = (f"[ERROR] {last_msg}"
                                       if (last_ok is False and last_msg)
                                       else "[BUSY] Action already running")

            # ── HUD overlay ────────────────────────────────────────────────
            conf_colour = (0, 220, 0) if conf >= CONFIDENCE_THRESHOLD else (0, 100, 255)
            ready_colour = (0, 220, 0) if ready else (0, 140, 255)

            cv2.putText(frame, "SpiderPi 5  |  CNN Inference  |  q:quit",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame,
                        f"Gesture: {pred_label:<12}  conf: {conf:.2f}",
                        (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.60, conf_colour, 2)
            cv2.putText(frame,
                        f"Stable : {stable_count}/{STABLE_FRAMES}  "
                        f"trigger: {'YES' if ready else 'NO '}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ready_colour, 2)
            cv2.putText(frame, status_text,
                        (10, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 2)

            cv2.imshow(WIN, frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Inference stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="SpiderPi 5 – run CNN gesture inference and trigger robot actions"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_PATH,
        help=f"Path to ONNX model file (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--labels", default=DEFAULT_LABELS_PATH,
        help=f"Path to gesture_labels.json (default: {DEFAULT_LABELS_PATH})",
    )
    args = parser.parse_args()
    run_inference(args.model, args.labels)


if __name__ == "__main__":
    main()
