"""Test if all AI services can be properly initialized."""
import os
import sys

print("="*70)
print("SENSESYNC AI SERVICES DIAGNOSTIC")
print("="*70)

# Check Python and paths
print(f"\nPython executable: {sys.executable}")
print(f"Current directory: {os.getcwd()}")

# Check gesture files
gestures_dir = os.path.join(os.getcwd(), "gestures")
print(f"\nGestures directory: {gestures_dir}")
if os.path.exists(gestures_dir):
    npy_files = [f for f in os.listdir(gestures_dir) if f.endswith('.npy')]
    print(f"  [OK] Exists - {len(npy_files)} gesture files found: {npy_files[:3]}...")
else:
    print(f"  [ERROR] Does NOT exist")

# Try importing all dependencies
print("\n" + "-"*70)
print("CHECKING DEPENDENCIES")
print("-"*70)

deps = {
    "numpy": False,
    "cv2 (opencv-python)": False,
    "PIL (Pillow)": False,
    "speech_recognition": False,
    "face_recognition": False,
    "cvzone": False,
    "mediapipe": False,
    "dlib": False,
    "pyttsx3": False,
    "ultralytics (YOLO)": False,
}

try:
    import numpy
    deps["numpy"] = True
except: pass

try:
    import cv2
    deps["cv2 (opencv-python)"] = True
except: pass

try:
    from PIL import Image
    deps["PIL (Pillow)"] = True
except: pass

try:
    import speech_recognition
    deps["speech_recognition"] = True
except: pass

try:
    import face_recognition
    deps["face_recognition"] = True
except: pass

try:
    import cvzone
    deps["cvzone"] = True
except: pass

try:
    import mediapipe
    deps["mediapipe"] = True
except: pass

try:
    import dlib
    deps["dlib"] = True
except: pass

try:
    import pyttsx3
    deps["pyttsx3"] = True
except: pass

try:
    import ultralytics
    deps["ultralytics (YOLO)"] = True
except: pass

for name, available in deps.items():
    status = "[OK]" if available else "[ERROR-MISSING]"
    print(f"  {name:35} {status}")

# Check if services can initialize
print("\n" + "-"*70)
print("CHECKING AI SERVICES")
print("-"*70)

try:
    from ai_services import (
        FACE_RECOGNITION_AVAILABLE,
        CVZONE_AVAILABLE,
        gesture_service,
        face_recognition_service,
    )
    print(f"  FACE_RECOGNITION_AVAILABLE:       {'[OK] YES' if FACE_RECOGNITION_AVAILABLE else '[ERROR] NO'}")
    print(f"  CVZONE_AVAILABLE:                  {'[OK] YES' if CVZONE_AVAILABLE else '[ERROR] NO'}")
    print(f"  gesture_service:                   {'[OK] Created' if gesture_service else '[ERROR] None'}")
    if gesture_service:
        print(f"    - _available:                    {'[OK] YES' if gesture_service._available else '[ERROR] NO'}")
    print(f"  face_recognition_service:         {'[OK] Created' if face_recognition_service else '[ERROR] None'}")
    if face_recognition_service:
        print(f"    - _available:                    {'[OK] YES' if face_recognition_service._available else '[ERROR] NO'}")
except Exception as e:
    print(f"[ERROR] importing services: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("DIAGNOSTIC COMPLETE")
print("="*70 + "\n")
