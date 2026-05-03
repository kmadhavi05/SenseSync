"""
SenseSync – setup_gestures.py
==============================
Run this ONCE to create the gestures/ folder and capture starter gestures.

Usage:
    python setup_gestures.py

It walks you through capturing each gesture one at a time.
For each gesture:
  1. A window opens showing your camera.
  2. Hold the gesture steady in front of the camera.
  3. The script auto-captures 30 samples over ~3 seconds.
  4. Press ESC to skip to the next gesture early.

After running, you will have:
    gestures/
        HELP.npy
        HI.npy
        GOODBYE.npy
        PLEASE.npy
        THANKYOU.npy
        YES.npy
        NO.npy
        EMERGENCY.npy
        ILOVEYOU.npy
        WATER.npy
        PAIN.npy
        STOP.npy

You can add more gestures any time with:
    python final_pred.py --capture YOUR_GESTURE_NAME
"""

import os
import sys

# Add project root to path so we can import final_pred
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.audio_utils import speak
from final_pred import capture_gesture
STARTER_GESTURES = [
    "HI",
    "HELP",
    "YES",
    "NO",
    "PLEASE",
    "THANKYOU",
    "GOODBYE",
    "EMERGENCY",
    "ILOVEYOU",
    "WATER",
    "PAIN",
    "STOP",
]

print("=" * 60)
print("  SenseSync – Gesture Dataset Setup")
print("=" * 60)
print()
print("  This will capture starter gesture samples.")
print("  Hold each gesture STEADY in front of the camera.")
print("  Each gesture takes ~3 seconds to capture.")
print()
print("  Gestures to capture:")
for i, g in enumerate(STARTER_GESTURES, 1):
    print(f"    {i:2}. {g}")
print()
input("  Press ENTER to start, or Ctrl+C to cancel... ")
print()

for i, gesture in enumerate(STARTER_GESTURES, 1):
    print(f"\n[{i}/{len(STARTER_GESTURES)}] Preparing: {gesture}")
    print(f"  → When the camera window opens, show the '{gesture}' gesture.")
    input(f"  → Press ENTER when ready...")
    capture_gesture(gesture)
    print(f"  ✅  '{gesture}' captured.\n")

print()
print("=" * 60)
print("  All gestures captured!")
print("  Run:  python final_pred.py")
print("  to start real-time gesture detection.")
print("=" * 60)