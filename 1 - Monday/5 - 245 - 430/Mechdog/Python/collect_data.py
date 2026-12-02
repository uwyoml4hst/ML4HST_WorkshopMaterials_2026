"""
MechDog Gesture Data Collection
================================
Connects to the ESP32-S3 CAM over USB serial and captures labeled
gesture images for training.

Requirements:
    pip install opencv-python numpy pyserial

Usage:
    1. Flash gesture_cam_serial sketch to the S3 CAM
    2. Close Arduino Serial Monitor
    3. Set COM_PORT below to match your S3 CAM port (e.g. 'COM4')
    4. Run this script from IDLE or the command line:
           python collect_data.py

Controls (in the preview window):
    1  =  Save frame as FIST
    2  =  Save frame as THUMBS_UP
    3  =  Save frame as FINGER_GUN
    4  =  Save frame as OK_SYMBOL
    0  =  Save frame as NO_GESTURE
    Q  =  Quit

Target: 200+ images per class.
Saved images go into dataset/fist/, dataset/thumbs_up/, etc.
"""

import cv2
import os
import serial
import struct
import time
import numpy as np
from datetime import datetime

# ---------------------------------------------------------------
# CONFIGURATION — edit these values before running
# ---------------------------------------------------------------
COM_PORT    = 'COM4'       # S3 CAM serial port (check Device Manager)
BAUD_RATE   = 921600       # must match Serial.begin() in the sketch
DATASET_DIR = 'dataset'    # folder where images are saved
IMG_SIZE    = 96           # resize all saved images to 96x96 for training

# Gesture classes — key pressed : folder name
CLASSES = {
    '1': 'fist',
    '2': 'thumbs_up',
    '3': 'finger_gun',
    '4': 'ok_symbol',
    '0': 'no_gesture',
}
# ---------------------------------------------------------------


def setup_directories():
    """Create dataset subdirectories if they don't exist."""
    for cls in CLASSES.values():
        os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)


def count_images():
    """Print current image count per class."""
    print('\n--- Current dataset count ---')
    for cls in CLASSES.values():
        path = os.path.join(DATASET_DIR, cls)
        count = len([f for f in os.listdir(path) if f.endswith('.jpg')])
        bar = '\u2588' * (count // 5)
        print(f'  {cls:<15} {count:>4} images  {bar}')
    print('-----------------------------\n')


def capture_frame(ser):
    """
    Send capture command to ESP32 and read back one JPEG frame.
    Returns a decoded BGR image (numpy array) or None on failure.
    """
    ser.reset_input_buffer()
    ser.write(b'C')

    # Read 4-byte little-endian length header
    len_bytes = ser.read(4)
    if len(len_bytes) < 4:
        return None

    length = struct.unpack('<I', len_bytes)[0]
    if length == 0 or length > 200000:
        return None

    jpg_data = ser.read(length)
    if len(jpg_data) < length:
        return None

    img = cv2.imdecode(np.frombuffer(jpg_data, dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    return img


def save_frame(frame, class_name):
    """Resize frame to IMG_SIZE x IMG_SIZE and save as JPEG."""
    resized   = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    filename  = f'{class_name}_{timestamp}.jpg'
    filepath  = os.path.join(DATASET_DIR, class_name, filename)
    cv2.imwrite(filepath, resized)
    return filename


def draw_overlay(display, saved_counts):
    """Draw class counts and instructions onto the preview frame."""
    y = 20
    for key, cls in CLASSES.items():
        total = len([f for f in os.listdir(os.path.join(DATASET_DIR, cls))
                     if f.endswith('.jpg')])
        text  = f'[{key}] {cls}: {total}'
        color = (0, 255, 0) if saved_counts.get(cls, 0) > 0 else (180, 180, 180)
        cv2.putText(display, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 22

    cv2.putText(display, f'Target: {200} per class | Q to quit',
                (10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)


def main():
    print('=== MechDog Gesture Data Collection ===')
    print(f'Port: {COM_PORT} | Baud: {BAUD_RATE}')
    print()
    print('Controls:')
    for key, cls in CLASSES.items():
        print(f'  [{key}]  Save as {cls.upper()}')
    print('  [Q]  Quit')
    print()

    setup_directories()
    count_images()

    # Open serial port
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=5)
    except serial.SerialException as e:
        print(f'[ERROR] Could not open {COM_PORT}: {e}')
        print('Check that:')
        print('  - The S3 CAM is plugged in via USB-C')
        print('  - Arduino Serial Monitor is fully closed')
        print('  - COM_PORT matches Device Manager')
        input('Press Enter to exit...')
        return

    print(f'[OK] Opened {COM_PORT}')
    print('[INFO] Waiting for S3 CAM to boot...')
    time.sleep(2.5)
    ser.reset_input_buffer()

    # Sanity check — grab one test frame
    test_frame = capture_frame(ser)
    if test_frame is None:
        print('[ERROR] No frame received from S3 CAM.')
        print('Check the sketch is flashed and Serial Monitor is closed.')
        ser.close()
        input('Press Enter to exit...')
        return

    print(f'[OK] Test frame received: {test_frame.shape}')
    print('[INFO] Preview window opening...')
    print()

    saved_counts = {cls: 0 for cls in CLASSES.values()}

    while True:
        frame = capture_frame(ser)
        if frame is None:
            print('[WARN] Dropped frame, retrying...')
            continue

        # Build display (upscaled preview)
        display = cv2.resize(frame, (480, 480))
        draw_overlay(display, saved_counts)

        cv2.imshow('MechDog Capture | Press 0-3 to save, Q to quit', display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q')):
            print('\nQuitting...')
            break

        key_char = chr(key)
        if key_char in CLASSES:
            class_name = CLASSES[key_char]
            filename   = save_frame(frame, class_name)
            saved_counts[class_name] += 1
            print(f'[SAVED] {class_name:<15} -> {filename}'
                  f'  (session total: {saved_counts[class_name]})')

    cv2.destroyAllWindows()
    ser.close()

    print()
    print('=== Session Summary ===')
    for cls, count in saved_counts.items():
        print(f'  {cls:<15} {count} saved this session')
    print()
    count_images()
    print('Done. Zip the dataset/ folder and upload to Colab to train.')
    input('Press Enter to exit...')


if __name__ == '__main__':
    main()
