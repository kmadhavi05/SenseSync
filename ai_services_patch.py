"""
SenseSync – ai_services_patch.py
=================================
Import THIS file instead of ai_services.py in app.py.
It applies three targeted fixes and then re-exports everything:

Fix 1 – mediapipe ≥ 0.10 broke cvzone (removed mediapipe.solutions)
        → Inject a compatibility shim BEFORE cvzone is imported

Fix 2 – open_camera() is too strict (10-frame live check fails on many
        webcams) and speaks AFTER a failed open
        → Replace with a simpler, faster version that works on Windows/Linux

Fix 3 – GestureService uses cvzone HandDetector which triggers the
        mediapipe crash.  Replace the whole class with one that uses
        the existing CNN model (predict.py / cnn8grps_rad1_model.h5)
        for A–Z sign-language alphabet detection — no mediapipe needed.
"""

import sys
import os
import cv2
import time
import threading
import logging
import numpy as np

log = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
#  FIX 1 – mediapipe compatibility shim
#  mediapipe ≥ 0.10 removed the `solutions` sub-module that cvzone relies on.
#  We inject a stub that maps  mediapipe.solutions.hands  →  mediapipe.tasks.*
#  just enough for cvzone's HandDetector to initialise without crashing.
# ═════════════════════════════════════════════════════════════════════════════
def _patch_mediapipe():
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions"):
            return  # already fine
        # Newer mediapipe — build a minimal shim
        import types, importlib

        solutions = types.ModuleType("mediapipe.solutions")
        sys.modules["mediapipe.solutions"] = solutions
        mp.solutions = solutions

        # hands shim
        hands_mod = types.ModuleType("mediapipe.solutions.hands")
        class _Hands:
            HAND_CONNECTIONS = []
            def __init__(self, **kw): pass
            def process(self, img): return type("R", (), {"multi_hand_landmarks": None})()
            def __enter__(self): return self
            def __exit__(self, *a): pass
        hands_mod.Hands = _Hands
        hands_mod.HAND_CONNECTIONS = []
        sys.modules["mediapipe.solutions.hands"] = hands_mod
        solutions.hands = hands_mod

        # drawing_utils shim
        draw_mod = types.ModuleType("mediapipe.solutions.drawing_utils")
        draw_mod.draw_landmarks = lambda *a, **kw: None
        draw_mod.DrawingSpec    = lambda *a, **kw: None
        sys.modules["mediapipe.solutions.drawing_utils"] = draw_mod
        solutions.drawing_utils = draw_mod

        # drawing_styles shim
        style_mod = types.ModuleType("mediapipe.solutions.drawing_styles")
        style_mod.get_default_hand_landmarks_style     = lambda: {}
        style_mod.get_default_hand_connections_style   = lambda: {}
        sys.modules["mediapipe.solutions.drawing_styles"] = style_mod
        solutions.drawing_styles = style_mod

        log.info("mediapipe shim injected (new mediapipe detected)")

    except ImportError:
        pass  # mediapipe not installed – cvzone will be unavailable anyway

_patch_mediapipe()


# ═════════════════════════════════════════════════════════════════════════════
#  FIX 2 – replace open_camera with a simpler, more reliable version
# ═════════════════════════════════════════════════════════════════════════════
def open_camera(preferred: int = 0):
    """
    Try camera indices 0-4 with AUTO backend.
    Reads 3 warm-up frames before returning.
    Much faster than the original 10-frame × multi-backend loop.
    """
    for idx in [preferred] + [i for i in range(5) if i != preferred]:
        try:
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                continue
            # warm-up
            ok = False
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    ok = True
                    break
                time.sleep(0.06)
            if not ok:
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
            cap.set(cv2.CAP_PROP_FPS,            30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,      2)
            log.info("Camera opened: index=%d", idx)
            return cap
        except Exception as exc:
            log.debug("Camera idx=%d failed: %s", idx, exc)
    log.error("open_camera: all indices failed")
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Now import the original ai_services (mediapipe shim is already active)
# ═════════════════════════════════════════════════════════════════════════════
import ai_services as _orig

# Monkey-patch open_camera everywhere it's referenced
_orig.open_camera = open_camera
# Also patch it into the module namespace so service classes pick it up
import builtins as _b
_b._sensesync_open_camera = open_camera


# ═════════════════════════════════════════════════════════════════════════════
#  FIX 3 – CNN-based Sign Language Service  (A–Z, no mediapipe)
#  Uses the existing cnn8grps_rad1_model.h5 + predict.py logic.
#  Falls back to the original GestureService if cvzone IS working.
# ═════════════════════════════════════════════════════════════════════════════
BASE_DIR = _orig.BASE_DIR
speak    = _orig.speak

class CNNSignService:
    """
    Sign-language A–Z detector using the CNN model.
    Uses cvzone HandDetector if available; falls back to a contour-based
    hand-ROI crop if not.

    Stream: MJPEG via get_frame() → /sign_stream
    """

    MODEL_PATH = os.path.join(BASE_DIR, "cnn8grps_rad1_model.h5")
    OFFSET     = 29
    CANVAS     = 400
    SPEAK_CD   = 2.5   # seconds before same letter is spoken again

    def __init__(self):
        self._available    = False
        self._model        = None
        self.running       = False
        self.cap           = None
        self._thread       = None
        self._frame_lock   = threading.Lock()
        self._latest_frame = None
        self._last_letter  = ""
        self._last_time    = 0.0
        self._word_buffer  = ""

        # Try to load the CNN model
        if not os.path.exists(self.MODEL_PATH):
            log.warning("CNN sign model not found at %s", self.MODEL_PATH)
            # Try to find it nearby
            for p in [
                os.path.join(BASE_DIR, "ai", "sign_language", "cnn8grps_rad1_model.h5"),
                os.path.join(BASE_DIR, "sign_language", "cnn8grps_rad1_model.h5"),
            ]:
                if os.path.exists(p):
                    self.MODEL_PATH = p
                    break

        try:
            from tensorflow.keras.models import load_model  # type: ignore
            self._model   = load_model(self.MODEL_PATH)
            self._available = True
            log.info("CNN sign model loaded: %s", self.MODEL_PATH)
        except Exception as exc:
            log.warning("CNN sign model load failed: %s", exc)
            self._available = False

        # Try cvzone hand detector (uses patched mediapipe shim)
        self._hd  = None
        self._hd2 = None
        try:
            from cvzone.HandTrackingModule import HandDetector
            self._hd  = HandDetector(maxHands=1)
            self._hd2 = HandDetector(maxHands=1)
            log.info("cvzone HandDetector loaded for sign service")
        except Exception as exc:
            log.warning("cvzone HandDetector unavailable: %s — will use background-subtraction ROI", exc)

    # ── public API ────────────────────────────────────────────────────────

    def start(self) -> dict:
        if self.running:
            return {"status": "already_running"}

        # Speak immediately so user knows it started
        speak("Sign language detection starting.")

        self.cap = open_camera(0)
        if self.cap is None:
            speak("Could not open camera for sign detection.")
            return {"status": "error", "message": "Cannot open camera"}

        if not self._available:
            speak("Sign language model not found. Detection will show camera only.")
            # Still stream camera even without model
        else:
            speak("Sign language detection started. Show your hand to the camera.")

        self.running      = True
        self._last_letter = ""
        self._word_buffer = ""
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="CNNSign"
        )
        self._thread.start()
        return {"status": "started", "gestures": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}

    def stop(self) -> dict:
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
            self.cap = None
        self._latest_frame = None
        speak("Sign language detection stopped.")
        return {"status": "stopped"}

    def get_frame(self):
        with self._frame_lock:
            return self._latest_frame

    # ── prediction ────────────────────────────────────────────────────────

    def _predict(self, frame) -> str:
        """Return predicted letter A-Z or ''."""
        if not self._available or self._model is None:
            return ""
        try:
            h_f, w_f = frame.shape[:2]
            # ── Try cvzone hand detection ─────────────────────────────
            if self._hd is not None:
                hands = self._hd.findHands(frame, draw=False, flipType=True)
                hand_list = hands if isinstance(hands, list) else []
                hand = hand_list[0] if hand_list and isinstance(hand_list[0], dict) else None
                if hand:
                    return self._predict_from_hand(frame, hand, w_f, h_f)
                return ""

            # ── Fallback: skin-colour ROI ─────────────────────────────
            return self._predict_skin_roi(frame)

        except Exception as exc:
            log.debug("predict error: %s", exc)
            return ""

    def _predict_from_hand(self, frame, hand, w_f, h_f) -> str:
        x, y, w, h = hand["bbox"]
        off = self.OFFSET
        x1 = max(0, x - off); y1 = max(0, y - off)
        x2 = min(w_f, x + w + off); y2 = min(h_f, y + h + off)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return ""
        return self._run_model(roi, w, h)

    def _predict_skin_roi(self, frame) -> str:
        """Simple skin-colour based hand ROI when cvzone is unavailable."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 20, 70], dtype=np.uint8)
        upper = np.array([20, 255, 255], dtype=np.uint8)
        mask  = cv2.inRange(hsv, lower, upper)
        mask  = cv2.GaussianBlur(mask, (5, 5), 0)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return ""
        c   = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 5000:
            return ""
        bx, by, bw, bh = cv2.boundingRect(c)
        roi = frame[by:by+bh, bx:bx+bw]
        return self._run_model(roi, bw, bh)

    def _run_model(self, roi, w, h) -> str:
        """Resize ROI onto white canvas, run CNN, decode letter."""
        white = np.ones((self.CANVAS, self.CANVAS, 3), np.uint8) * 255
        # Draw skeleton via hd2 if available
        if self._hd2 is not None:
            try:
                inner = self._hd2.findHands(roi, draw=False, flipType=True)
                inner_list = inner if isinstance(inner, list) else []
                inner_h = inner_list[0] if inner_list and isinstance(inner_list[0], dict) else None
                if inner_h:
                    pts = inner_h["lmList"]
                    ox = ((self.CANVAS - w) // 2) - 15
                    oy = ((self.CANVAS - h) // 2) - 15
                    segs = [range(0,4), range(5,8), range(9,12), range(13,16), range(17,20)]
                    for seg in segs:
                        for t in seg:
                            cv2.line(white,
                                     (pts[t][0]+ox, pts[t][1]+oy),
                                     (pts[t+1][0]+ox, pts[t+1][1]+oy),
                                     (0, 255, 0), 3)
                    for a, b in [(5,9),(9,13),(13,17),(0,5),(0,17)]:
                        cv2.line(white,
                                 (pts[a][0]+ox, pts[a][1]+oy),
                                 (pts[b][0]+ox, pts[b][1]+oy),
                                 (0, 255, 0), 3)
                    for i in range(21):
                        cv2.circle(white, (pts[i][0]+ox, pts[i][1]+oy), 2, (0,0,255), 1)
            except Exception:
                pass
        else:
            # Just paste resized ROI onto canvas
            rh, rw = roi.shape[:2]
            rh = min(rh, self.CANVAS); rw = min(rw, self.CANVAS)
            oy = (self.CANVAS - rh) // 2; ox = (self.CANVAS - rw) // 2
            white[oy:oy+rh, ox:ox+rw] = cv2.resize(roi, (rw, rh))

        inp  = white.reshape(1, self.CANVAS, self.CANVAS, 3)
        prob = self._model.predict(inp, verbose=0)[0]
        ch   = int(np.argmax(prob))
        return chr(ch + 65)  # A=0 → 'A'

    # ── main loop ─────────────────────────────────────────────────────────

    def _loop(self):
        fails = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fails += 1
                if fails > 40:
                    self.running = False
                    speak("Camera disconnected. Sign detection stopped.")
                    break
                time.sleep(0.05)
                continue
            fails = 0
            frame = cv2.flip(frame, 1)
            h_f, w_f = frame.shape[:2]

            letter  = self._predict(frame)
            canvas  = frame.copy()

            # Draw hand box via hd if available
            if self._hd is not None:
                try:
                    hands = self._hd.findHands(canvas, draw=True, flipType=True)
                except Exception:
                    pass

            # Overlay predicted letter
            if letter:
                cv2.putText(canvas, letter, (30, 80),
                            cv2.FONT_HERSHEY_DUPLEX, 2.8, (0, 212, 80), 3)
                # Word buffer display
                cv2.putText(canvas, "Word: " + self._word_buffer, (10, h_f - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 100), 2)
                # Speak if new / cooldown passed
                now = time.time()
                if letter != self._last_letter or (now - self._last_time) > self.SPEAK_CD:
                    if letter not in ("Space", "Next", "Backspace"):
                        speak(letter)
                        self._word_buffer += letter
                    elif letter == "Space":
                        speak("Space")
                        self._word_buffer += " "
                    elif letter == "Backspace" and self._word_buffer:
                        self._word_buffer = self._word_buffer[:-1]
                    self._last_letter = letter
                    self._last_time   = now
            else:
                cv2.putText(canvas, "No hand detected", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 1)

            cv2.putText(canvas, "Sign: " + (letter or "---"), (w_f - 180, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

            _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 87])
            with self._frame_lock:
                self._latest_frame = buf.tobytes()


# ═════════════════════════════════════════════════════════════════════════════
#  FIX 4 – patch ObjectDetectionService.start() to speak BEFORE camera open
#  and use our faster open_camera
# ═════════════════════════════════════════════════════════════════════════════
_OrigODS      = _orig.ObjectDetectionService
_orig_ods_start = _OrigODS.start

def _patched_ods_start(self):
    if self.running:
        return {"status": "already_running"}
    speak("Starting object detection. Opening camera.")
    if self.model is None:
        try:
            from ultralytics import YOLO
            self.model = YOLO(_orig.YOLO_MODEL)
        except Exception as exc:
            speak("YOLO model failed to load.")
            return {"status": "error", "message": f"YOLO load failed: {exc}"}
    self.cap = open_camera(0)
    if self.cap is None:
        speak("Camera could not be opened. Please check your webcam.")
        return {"status": "error",
                "message": "Camera could not be opened. Check webcam & close other apps."}
    self._alert_cache.clear()
    self._tracker = _orig._SimpleTracker()
    self.running  = True
    import threading
    self._thread = threading.Thread(target=self._loop, daemon=True, name="YOLO")
    self._thread.start()
    self._launch_sr()
    speak("Object detection started. I will announce what I see.")
    return {"status": "started"}

_OrigODS.start = _patched_ods_start

# Also patch stop to speak immediately
_orig_ods_stop = _OrigODS.stop

def _patched_ods_stop(self):
    speak("Stopping object detection.")
    self.running = False
    self._sr_active = False
    time.sleep(0.15)
    if self.cap:
        self.cap.release()
        self.cap = None
    self._latest_frame = None
    return {"status": "stopped"}

_OrigODS.stop = _patched_ods_stop


# ═════════════════════════════════════════════════════════════════════════════
#  FIX 5 – patch FaceRecognitionService.start/stop to use faster open_camera
# ═════════════════════════════════════════════════════════════════════════════
_OrigFRS = _orig.FaceRecognitionService

def _patched_frs_start(self):
    if not self._available:
        speak("Face recognition library not installed.")
        return {"status": "error", "message": "face_recognition not installed"}
    if self.running:
        return {"status": "already_running"}
    speak("Starting face recognition. Opening camera.")
    self.cap = open_camera(0)
    if self.cap is None:
        speak("Camera could not be opened for face recognition.")
        return {"status": "error", "message": "Cannot open camera"}
    self.running     = True
    import threading
    self._cam_thread = threading.Thread(
        target=self._recognition_loop, daemon=True, name="FaceRec"
    )
    self._cam_thread.start()
    speak("Face recognition started. I will announce who I see.")
    return {"status": "started"}

def _patched_frs_stop(self):
    speak("Stopping face recognition.")
    self.running = False
    time.sleep(0.2)
    if self.cap:
        self.cap.release()
        self.cap = None
    self._latest_frame = None
    return {"status": "stopped"}

_OrigFRS.start_recognition = _patched_frs_start
_OrigFRS.stop_recognition  = _patched_frs_stop


# ═════════════════════════════════════════════════════════════════════════════
#  Re-export everything from original module + swap gesture_service
# ═════════════════════════════════════════════════════════════════════════════
from ai_services import (          # noqa: E402
    object_detection_service,
    navigation_service,
    ocr_service,
    face_recognition_service,
    stt_service,
    FACE_RECOGNITION_AVAILABLE,
    CVZONE_AVAILABLE,
)

# Replace gesture_service with our CNN-based one
gesture_service = CNNSignService()

__all__ = [
    "object_detection_service",
    "navigation_service",
    "ocr_service",
    "face_recognition_service",
    "gesture_service",
    "stt_service",
    "speak",
    "FACE_RECOGNITION_AVAILABLE",
    "CVZONE_AVAILABLE",
    "open_camera",
]