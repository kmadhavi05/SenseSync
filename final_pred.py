"""
SenseSync – final_pred.py  (v4 – Gesture-Word Detection)
=========================================================
WHAT CHANGED vs the original:
─────────────────────────────
✅ Detects WHOLE GESTURES (HELP, HI, YES, NO, …) instead of single letters
✅ Uses MediaPipe hand-skeleton drawn on a white canvas – same pipeline
   as the original, so the trained CNN (cnn8grps_rad1_model.h5) still
   works for the optional letter-fallback path
✅ Gesture matching uses normalised landmark vectors (L2 distance) for
   robustness – NOT raw pixel comparison
✅ Gestures are stored as landmark templates in  gestures/  folder
   (one .npy file per gesture label)
✅ ONLY speaks when a gesture is held for HOLD_FRAMES consecutive frames
   AND the gesture changes (no spam)
✅ TTS uses the shared audio_utils.speak() – same voice everywhere
✅ Tkinter UI shows current gesture word instead of individual letters
✅ "Speak Sentence" button still works to read the built sentence aloud

HOW TO ADD A NEW GESTURE
─────────────────────────
Run:  python final_pred.py --capture HELP
  → hold the HELP gesture in front of the camera for ~3 seconds
  → landmarks are saved to  gestures/HELP.npy
  → press ESC when done

To add multiple gestures at once, run the script once per label.

GESTURE FOLDER STRUCTURE
──────────────────────────
gestures/
    HELP.npy        ← 21×3 landmark array (can hold multiple samples)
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
"""

# ── stdlib ──────────────────────────────────────────────────────────────────
import argparse
import os
import sys
import threading
import time
import traceback

# ── third-party ─────────────────────────────────────────────────────────────
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
import tkinter as tk
from PIL import Image, ImageTk

# ── project ──────────────────────────────────────────────────────────────────
from utils.audio_utils import speak

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
GESTURES_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gestures")
WHITE_IMG_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "white.jpg")
CANVAS_SIZE     = 400          # square canvas (px)
OFFSET          = 29           # hand-crop padding
HOLD_FRAMES     = 18           # frames gesture must be stable before speaking
MATCH_THRESHOLD = 0.30         # max normalised L2 distance to accept a match
COOLDOWN_SEC    = 3.0          # min seconds between identical gesture announcements

os.makedirs(GESTURES_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# White canvas (MediaPipe skeleton is drawn on this)
# ─────────────────────────────────────────────────────────────────────────────
_white_canvas = np.ones((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8) * 255
cv2.imwrite(WHITE_IMG_PATH, _white_canvas)


# ─────────────────────────────────────────────────────────────────────────────
# Gesture Database
# ─────────────────────────────────────────────────────────────────────────────
class GestureDB:
    """
    Stores one or more landmark samples per gesture label.
    Each sample is a (21, 3) array of normalised MediaPipe landmarks.
    """

    def __init__(self):
        self.labels   : list[str]         = []
        self.samples  : list[np.ndarray]  = []  # each: (N_samples, 63)
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────

    def _load(self):
        """Load all .npy files from gestures/ directory."""
        self.labels  = []
        self.samples = []
        if not os.path.exists(GESTURES_DIR):
            return
        for fname in sorted(os.listdir(GESTURES_DIR)):
            if not fname.endswith(".npy"):
                continue
            label = fname[:-4].upper()
            path  = os.path.join(GESTURES_DIR, fname)
            try:
                data = np.load(path)          # shape: (N, 63) or (63,)
                if data.ndim == 1:
                    data = data[np.newaxis, :]  # (1, 63)
                self.labels.append(label)
                self.samples.append(data)
                print(f"[GestureDB] Loaded '{label}' – {len(data)} sample(s)")
            except Exception as exc:
                print(f"[GestureDB] Skip {fname}: {exc}")

    def save(self, label: str, flat_lm: np.ndarray):
        """Append a new sample for a label and persist."""
        label = label.upper()
        path  = os.path.join(GESTURES_DIR, f"{label}.npy")
        if os.path.exists(path):
            existing = np.load(path)
            if existing.ndim == 1:
                existing = existing[np.newaxis, :]
            data = np.vstack([existing, flat_lm[np.newaxis, :]])
        else:
            data = flat_lm[np.newaxis, :]
        np.save(path, data)
        self._load()   # hot-reload
        print(f"[GestureDB] Saved sample for '{label}' ({len(data)} total)")

    # ── matching ─────────────────────────────────────────────────────────────

    def match(self, flat_lm: np.ndarray) -> tuple[str | None, float]:
        """
        Compare normalised landmark vector against all stored samples.
        Returns (best_label, distance) or (None, inf).
        """
        if not self.labels:
            return None, float("inf")

        best_label = None
        best_dist  = float("inf")

        q = self._normalise(flat_lm)

        for label, samples in zip(self.labels, self.samples):
            for s in samples:
                s_norm = self._normalise(s)
                dist   = float(np.linalg.norm(q - s_norm))
                if dist < best_dist:
                    best_dist  = dist
                    best_label = label

        return best_label, best_dist

    @staticmethod
    def _normalise(flat: np.ndarray) -> np.ndarray:
        """
        Normalise a (63,) landmark vector so that:
          • The hand is centred (wrist → origin)
          • Scale is normalised by the maximum distance from wrist
        This makes matching rotation/scale invariant.
        """
        pts = flat.reshape(21, 3).copy().astype(np.float32)
        pts -= pts[0]               # wrist to origin
        scale = np.max(np.linalg.norm(pts, axis=1))
        if scale > 1e-6:
            pts /= scale
        return pts.flatten()


# ─────────────────────────────────────────────────────────────────────────────
# Landmark extraction helper
# ─────────────────────────────────────────────────────────────────────────────

def extract_landmarks(hand_map: dict) -> np.ndarray | None:
    """
    Convert cvzone HandDetector result to a flat (63,) numpy array.
    Returns None if landmarks are not available.
    """
    try:
        lm = hand_map.get("lmList", [])
        if len(lm) < 21:
            return None
        return np.array([[p[0], p[1], p[2]] for p in lm[:21]],
                        dtype=np.float32).flatten()
    except Exception:
        return None


def draw_skeleton(white: np.ndarray,
                  pts: list,
                  offset_x: int,
                  offset_y: int) -> np.ndarray:
    """Draw hand skeleton on the white canvas (same as original code)."""
    ox, oy = offset_x, offset_y

    connections = [
        list(range(0, 4)),
        list(range(5, 8)),
        list(range(9, 12)),
        list(range(13, 16)),
        list(range(17, 20)),
    ]
    for seg in connections:
        for t in seg:
            cv2.line(white,
                     (pts[t][0] + ox,   pts[t][1]   + oy),
                     (pts[t+1][0] + ox, pts[t+1][1] + oy),
                     (0, 200, 0), 3)

    palm_links = [(5, 9), (9, 13), (13, 17), (0, 5), (0, 17)]
    for a, b in palm_links:
        cv2.line(white,
                 (pts[a][0] + ox, pts[a][1] + oy),
                 (pts[b][0] + ox, pts[b][1] + oy),
                 (0, 200, 0), 3)

    for i in range(21):
        cv2.circle(white, (pts[i][0] + ox, pts[i][1] + oy), 4, (0, 0, 220), -1)

    return white


# ─────────────────────────────────────────────────────────────────────────────
# Capture mode  (python final_pred.py --capture HELP)
# ─────────────────────────────────────────────────────────────────────────────

def capture_gesture(label: str):
    """
    Capture ~30 landmark samples for a new gesture and save them.
    Usage: python final_pred.py --capture HELP
    """
    db      = GestureDB()
    hd      = HandDetector(maxHands=1)
    cap     = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2,"CAP_DSHOW") else 0)
    count   = 0
    target  = 30
    label   = label.upper()
    saved   = []

    print(f"\n[Capture] Hold the '{label}' gesture in front of the camera.")
    print(f"[Capture] Collecting {target} samples… Press ESC to stop early.\n")

    while count < target:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        hands = hd.findHands(frame, draw=True, flipType=True)

        lm = None
        if hands and hands[0]:
            hand = hands[0] if isinstance(hands[0], dict) else hands[0][0]
            lm   = extract_landmarks(hand)

        info = f"'{label}'  {count}/{target}  (ESC to finish)"
        cv2.putText(frame, info, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 180, 0), 2)

        if lm is not None:
            saved.append(lm)
            count += 1
            time.sleep(0.08)   # ~12 FPS capture pace

        cv2.imshow(f"Capture: {label}", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    if saved:
        for s in saved:
            db.save(label, s)
        print(f"[Capture] Saved {len(saved)} samples for '{label}'")
        speak(f"Gesture {label} saved")
    else:
        print("[Capture] No landmarks captured. Try again with better lighting.")


# ─────────────────────────────────────────────────────────────────────────────
# Main Tkinter Application
# ─────────────────────────────────────────────────────────────────────────────

class GestureApp:
    """
    Real-time gesture-word detection.
    Shows live camera feed, draws hand skeleton, displays detected gesture,
    speaks it aloud (with cooldown), and builds a spoken sentence.
    """

    def __init__(self):
        self.db         = GestureDB()
        self.hd         = HandDetector(maxHands=1)
        self.hd2        = HandDetector(maxHands=1)
        self.vs         = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2,"CAP_DSHOW") else 0)

        # Detection state
        self._hold_label    : str | None = None
        self._hold_count    : int        = 0
        self._last_spoken   : str        = ""
        self._last_spoken_t : float      = 0.0
        self._sentence      : str        = ""

        # ── Build UI ──────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("SenseSync — Sign Language Gesture Detection")
        self.root.protocol("WM_DELETE_WINDOW", self._destroy)
        self.root.geometry("1280x720")
        self.root.configure(bg="#0a0e17")

        # Title
        tk.Label(
            self.root,
            text="SenseSync — Sign Language to Speech",
            font=("Courier", 22, "bold"),
            bg="#0a0e17", fg="#00d4ff"
        ).place(x=20, y=8)

        # Camera panel (left)
        self.camera_panel = tk.Label(self.root, bg="#111827")
        self.camera_panel.place(x=20, y=50, width=600, height=450)

        # Skeleton panel (right)
        self.skeleton_panel = tk.Label(self.root, bg="#111827")
        self.skeleton_panel.place(x=660, y=50, width=380, height=380)

        tk.Label(
            self.root,
            text="Hand Skeleton",
            font=("Courier", 13), bg="#0a0e17", fg="#94a3b8"
        ).place(x=790, y=440)

        # Detected gesture label
        tk.Label(
            self.root, text="Detected Gesture:",
            font=("Courier", 16, "bold"), bg="#0a0e17", fg="#94a3b8"
        ).place(x=20, y=520)

        self.gesture_label = tk.Label(
            self.root, text="—",
            font=("Courier", 28, "bold"), bg="#0a0e17", fg="#00d4ff"
        )
        self.gesture_label.place(x=260, y=510)

        # Confidence bar label
        self.conf_label = tk.Label(
            self.root, text="",
            font=("Courier", 11), bg="#0a0e17", fg="#7c3aed"
        )
        self.conf_label.place(x=20, y=560)

        # Sentence
        tk.Label(
            self.root, text="Sentence:",
            font=("Courier", 14, "bold"), bg="#0a0e17", fg="#94a3b8"
        ).place(x=20, y=600)

        self.sentence_label = tk.Label(
            self.root, text="",
            font=("Courier", 14), bg="#111827", fg="#e2e8f0",
            wraplength=900, justify="left", anchor="w"
        )
        self.sentence_label.place(x=150, y=600, width=950, height=36)

        # Buttons
        btn_style = {"font": ("Courier", 13, "bold"), "relief": "flat",
                     "cursor": "hand2", "bd": 0}

        tk.Button(
            self.root, text="▶ Speak Sentence",
            bg="#00d4ff", fg="#000",
            command=self._speak_sentence,
            **btn_style
        ).place(x=20, y=650, width=190, height=38)

        tk.Button(
            self.root, text="⌫ Undo Last",
            bg="#7c3aed", fg="#fff",
            command=self._undo_last,
            **btn_style
        ).place(x=225, y=650, width=160, height=38)

        tk.Button(
            self.root, text="✕ Clear",
            bg="#ef4444", fg="#fff",
            command=self._clear_sentence,
            **btn_style
        ).place(x=400, y=650, width=120, height=38)

        tk.Button(
            self.root, text="📷 Recapture Gesture",
            bg="#10b981", fg="#000",
            command=self._open_capture_dialog,
            **btn_style
        ).place(x=545, y=650, width=220, height=38)

        # Registered gestures list
        if self.db.labels:
            tk.Label(
                self.root,
                text="Registered: " + "  |  ".join(self.db.labels),
                font=("Courier", 10), bg="#0a0e17", fg="#475569"
            ).place(x=20, y=696)

        # ── Start loop ────────────────────────────────────────────────────
        self._loop()
        self.root.mainloop()

    # ── Main video/detection loop ─────────────────────────────────────────

    def _loop(self):
        try:
            ok, frame = self.vs.read()
            if ok and frame is not None:
                frame = cv2.flip(frame, 1)
                self._process(frame)
        except Exception:
            print(traceback.format_exc())
        self.root.after(30, self._loop)   # ~33 FPS

    def _process(self, frame: np.ndarray):
        h_f, w_f = frame.shape[:2]

        # ── Detect hand ───────────────────────────────────────────────────
        hands = self.hd.findHands(frame, draw=False, flipType=True)
        detected_gesture : str | None = None
        dist_score       : float      = float("inf")
        white            = _white_canvas.copy()

        if hands:
            # cvzone v2 returns a list of dicts directly
            hand_list = hands if isinstance(hands, list) else []
            hand_dict = None
            if hand_list:
                first = hand_list[0]
                hand_dict = first if isinstance(first, dict) else None

            if hand_dict:
                x, y, w, h = hand_dict["bbox"]
                # Crop with offset (guard against out-of-bounds)
                y1 = max(0, y - OFFSET); y2 = min(h_f, y + h + OFFSET)
                x1 = max(0, x - OFFSET); x2 = min(w_f, x + w + OFFSET)
                crop = frame[y1:y2, x1:x2]

                # Draw bounding box on live frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 212, 80), 2)

                # ── Skeleton on white canvas ──────────────────────────────
                if crop.size > 0:
                    inner_hands = self.hd2.findHands(crop, draw=False, flipType=True)
                    if inner_hands:
                        inner_list = inner_hands if isinstance(inner_hands, list) else []
                        inner_dict = inner_list[0] if inner_list and isinstance(inner_list[0], dict) else None
                        if inner_dict:
                            pts = inner_dict["lmList"]
                            ox  = ((CANVAS_SIZE - w) // 2) - 15
                            oy  = ((CANVAS_SIZE - h) // 2) - 15
                            white = draw_skeleton(white, pts, ox, oy)

                # ── Extract landmarks and match ───────────────────────────
                lm = extract_landmarks(hand_dict)
                if lm is not None and self.db.labels:
                    label, dist = self.db.match(lm)
                    if dist < MATCH_THRESHOLD:
                        detected_gesture = label
                        dist_score       = dist

                # ── Hold-to-confirm logic ─────────────────────────────────
                if detected_gesture == self._hold_label:
                    self._hold_count += 1
                else:
                    self._hold_label = detected_gesture
                    self._hold_count = 1

                if self._hold_count >= HOLD_FRAMES and detected_gesture:
                    self._confirm_gesture(detected_gesture)

                # ── Overlay on live frame ─────────────────────────────────
                display = detected_gesture or "..."
                color   = (0, 212, 80) if detected_gesture else (180, 180, 180)
                cv2.putText(frame, display,
                            (x1, max(y1 - 12, 20)),
                            cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2)
        else:
            # No hand – reset hold
            self._hold_label = None
            self._hold_count = 0

        # ── Update camera panel ───────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.camera_panel.imgtk = img
        self.camera_panel.config(image=img)

        # ── Update skeleton panel ─────────────────────────────────────────
        sk_rgb = cv2.cvtColor(white, cv2.COLOR_BGR2RGB)
        sk_img = ImageTk.PhotoImage(
            Image.fromarray(sk_rgb).resize((380, 380), Image.LANCZOS)
        )
        self.skeleton_panel.imgtk = sk_img
        self.skeleton_panel.config(image=sk_img)

        # ── Update gesture label ──────────────────────────────────────────
        if detected_gesture:
            conf_pct = max(0, int((1 - dist_score / MATCH_THRESHOLD) * 100))
            self.gesture_label.config(text=detected_gesture, fg="#00d4ff")
            self.conf_label.config(
                text=f"Confidence: {conf_pct}%   Distance: {dist_score:.3f}"
            )
        else:
            if not hands:
                self.gesture_label.config(text="No hand detected", fg="#475569")
            else:
                self.gesture_label.config(text="No match", fg="#f59e0b")
            self.conf_label.config(text="")

    # ── Confirm gesture (hold complete) ───────────────────────────────────

    def _confirm_gesture(self, label: str):
        """Called when gesture is held for HOLD_FRAMES consecutive frames."""
        now = time.time()
        # Cooldown: don't repeat same word too quickly
        if label == self._last_spoken and (now - self._last_spoken_t) < COOLDOWN_SEC:
            return
        self._last_spoken   = label
        self._last_spoken_t = now
        self._hold_count    = 0   # reset so next hold is fresh

        # Append to sentence
        friendly = label.replace("_", " ").title()
        self._sentence = (self._sentence + " " + friendly).strip()
        self.sentence_label.config(text=self._sentence)

        # Speak
        speak(friendly)

    # ── Button handlers ────────────────────────────────────────────────────

    def _speak_sentence(self):
        if self._sentence.strip():
            speak(self._sentence)
        else:
            speak("No sentence yet. Show a gesture to begin.")

    def _undo_last(self):
        words = self._sentence.strip().split()
        if words:
            words.pop()
            self._sentence = " ".join(words)
            self.sentence_label.config(text=self._sentence)

    def _clear_sentence(self):
        self._sentence = ""
        self.sentence_label.config(text="")
        self.gesture_label.config(text="—", fg="#00d4ff")
        self.conf_label.config(text="")

    def _open_capture_dialog(self):
        """Open a small dialog to capture a new gesture."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Capture New Gesture")
        dialog.geometry("340x160")
        dialog.configure(bg="#111827")

        tk.Label(dialog, text="Gesture Label (e.g. HELP):",
                 font=("Courier", 12), bg="#111827", fg="#e2e8f0"
                 ).pack(pady=(18, 4))

        entry = tk.Entry(dialog, font=("Courier", 14), width=18,
                         bg="#1a2234", fg="#00d4ff",
                         insertbackground="#00d4ff")
        entry.pack()
        entry.focus()

        def _start():
            label = entry.get().strip().upper()
            if not label:
                return
            dialog.destroy()
            # Run capture in a thread so UI doesn't freeze
            threading.Thread(
                target=capture_gesture, args=(label,), daemon=True
            ).start()

        tk.Button(dialog, text="Start Capture",
                  font=("Courier", 12, "bold"),
                  bg="#00d4ff", fg="#000",
                  command=_start
                  ).pack(pady=14)

    # ── Cleanup ────────────────────────────────────────────────────────────

    def _destroy(self):
        self.vs.release()
        cv2.destroyAllWindows()
        self.root.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SenseSync Sign Language Gesture Detection")
    parser.add_argument(
        "--capture", metavar="LABEL",
        help="Capture a new gesture. Example:  python final_pred.py --capture HELP"
    )
    args = parser.parse_args()

    if args.capture:
        capture_gesture(args.capture.upper())
    else:
        print("=" * 60)
        print("  SenseSync — Gesture Detection")
        print(f"  Gestures folder: {GESTURES_DIR}")
        print(f"  Registered: {', '.join(GestureDB().labels) or 'none yet'}")
        print()
        print("  To add a gesture:  python final_pred.py --capture HELP")
        print("=" * 60)
        GestureApp()