"""
SenseSync – ai_services.py  (v8 – Merged Final)
=================================================
Merged from v7 + v8:
  • open_camera(): CAP_DSHOW on Windows, 640x480, buffer=1  (v8)
  • ObjectDetectionService: lower conf thresholds, far-away detection,
    imgsz=416, distance calibrated for 480p  (v8)
  • GestureService: re-inits MediaPipe on every start(), lower confidence,
    model_complexity=0, HOLD_FRAMES=6, thumbs-down bug fixed,
    _confirm no longer resets hold_count, complete _loop()  (v8)
  • SpeechToTextService: included from v7
  • All services track their own running state and release camera on stop()
  • ObjectDetectionService.get_frame(): always returns bytes (never None)
  • mediapipe shim only patches what is genuinely missing
  • No cv2.imshow anywhere
"""

# ── mediapipe compatibility shim (run BEFORE any cvzone import) ──────────────
import sys as _sys, types as _types

def _patch_mediapipe_for_cvzone():
    try:
        import mediapipe as _mp
        if not hasattr(_mp, "solutions"):
            solutions = _types.ModuleType("mediapipe.solutions")
            _sys.modules["mediapipe.solutions"] = solutions
            _mp.solutions = solutions
        solutions = _mp.solutions
        for sub in ("hands", "drawing_utils", "drawing_styles"):
            full_key = f"mediapipe.solutions.{sub}"
            if full_key not in _sys.modules and not hasattr(solutions, sub):
                m = _types.ModuleType(full_key)
                if sub == "hands":
                    class _StubHands:
                        HAND_CONNECTIONS = []
                        def __init__(self, **kw): pass
                        def process(self, img):
                            return _types.SimpleNamespace(multi_hand_landmarks=None)
                        def __enter__(self): return self
                        def __exit__(self, *a): pass
                    m.Hands = _StubHands
                    m.HAND_CONNECTIONS = []
                elif sub == "drawing_utils":
                    m.draw_landmarks = lambda *a, **kw: None
                    m.DrawingSpec    = lambda *a, **kw: None
                elif sub == "drawing_styles":
                    m.get_default_hand_landmarks_style   = lambda: {}
                    m.get_default_hand_connections_style = lambda: {}
                _sys.modules[full_key] = m
                setattr(solutions, sub, m)
    except ImportError:
        pass

_patch_mediapipe_for_cvzone()
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import io
import json
import logging
import os
import threading
import time
from collections import defaultdict

import numpy as np
import requests
import speech_recognition as sr
from PIL import Image, ImageEnhance, ImageFilter
from utils.audio_utils import speak

try:
    import pytesseract
    _TESS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(_TESS_PATH):
        pytesseract.pytesseract.tesseract_cmd = _TESS_PATH
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    FACE_RECOGNITION_AVAILABLE = False

CVZONE_AVAILABLE = False
try:
    import cvzone                                        # noqa
    from cvzone.HandTrackingModule import HandDetector  # noqa
    CVZONE_AVAILABLE = True
except Exception:
    pass

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
FACES_JSON = os.path.join(BASE_DIR, "faces.json")
FACES_DIR  = os.path.join(BASE_DIR, "faces")
GESTURES_DIR = os.path.join(BASE_DIR, "gestures")
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(GESTURES_DIR, exist_ok=True)

def _pick_yolo_model() -> str:
    for name in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
        p = os.path.join(BASE_DIR, name)
        if os.path.exists(p):
            return p
    return "yolov8n.pt"   # auto-download

YOLO_MODEL = _pick_yolo_model() if YOLO_AVAILABLE else ""

# ── Lower thresholds to detect far-away objects/persons ──────────────────────
CLASS_CONF = {
    "person": 0.35, "dog": 0.38, "cat": 0.38, "bird": 0.35,
    "car": 0.40, "truck": 0.40, "bus": 0.40, "motorcycle": 0.38,
    "bicycle": 0.35, "train": 0.40, "boat": 0.35,
    "traffic light": 0.35, "stop sign": 0.38, "fire hydrant": 0.35,
    "bottle": 0.33, "cell phone": 0.33, "laptop": 0.35,
    "backpack": 0.33, "handbag": 0.33, "suitcase": 0.35,
    "umbrella": 0.33, "chair": 0.35, "couch": 0.35,
    "bed": 0.38, "dining table": 0.35, "tv": 0.38,
    "knife": 0.33, "scissors": 0.33, "cup": 0.30,
    "bowl": 0.30, "book": 0.30, "clock": 0.33,
    "potted plant": 0.33, "sports ball": 0.33,
}
CLASS_FRIENDLY = {
    "person": "person", "dog": "dog", "cat": "cat", "bird": "bird",
    "car": "car", "truck": "truck", "bus": "bus",
    "motorcycle": "motorcycle", "bicycle": "bicycle", "train": "train",
    "traffic light": "traffic light", "stop sign": "stop sign",
    "fire hydrant": "fire hydrant", "bottle": "bottle",
    "cell phone": "cell phone", "laptop": "laptop",
    "backpack": "backpack", "handbag": "bag", "suitcase": "suitcase",
    "umbrella": "umbrella", "chair": "chair", "couch": "sofa",
    "bed": "bed", "dining table": "table", "tv": "television",
    "knife": "knife", "scissors": "scissors", "cup": "cup",
    "bowl": "bowl", "book": "book", "clock": "clock",
    "potted plant": "plant", "sports ball": "ball",
}
CLASS_COOLDOWN = {
    "person": 3.5, "car": 3.0, "truck": 3.0, "bus": 3.0,
    "motorcycle": 3.0, "bicycle": 3.5, "dog": 4.0,
    "traffic light": 5.0, "stop sign": 6.0,
}
DEFAULT_COOLDOWN = 5.0


# ─────────────────────────────────────────────────────────────────────────────
# PLACEHOLDER FRAME – used by all services before camera warms up
# ─────────────────────────────────────────────────────────────────────────────
def _make_placeholder(text="Starting camera..."):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, text, (60, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

_PLACEHOLDER = _make_placeholder()


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA OPENER  (v8: CAP_DSHOW on Windows, 640x480, buffer=1)
# ─────────────────────────────────────────────────────────────────────────────
def open_camera(preferred: int = 0):
    """Try camera indices 0-4. Returns working VideoCapture or None."""
    import platform
    indices = [preferred] + [i for i in range(5) if i != preferred]
    for idx in indices:
        try:
            # DirectShow backend on Windows prevents MJPEG stream stalls
            if platform.system() == "Windows":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                continue
            # warm-up frames
            ok = False
            for _ in range(8):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    ok = True; break
                time.sleep(0.05)
            if not ok:
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS,           30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,     1)   # prevent stale frames
            log.info("Camera opened: index=%d", idx)
            return cap
        except Exception as exc:
            log.debug("Camera idx=%d: %s", idx, exc)
    log.error("open_camera: all indices failed")
    return None


# ═════════════════════════════════════════════════════════════════════════════
# IoU TRACKER
# ═════════════════════════════════════════════════════════════════════════════
class _SimpleTracker:
    _IOU_THRESH = 0.25
    _MAX_MISS   = 8

    def __init__(self):
        self._next_id = 1
        self._tracks  = {}

    def update(self, detections):
        for t in self._tracks.values():
            t["miss"] += 1
        assigned = set()
        result = []
        for det in detections:
            best_iou, best_id = self._IOU_THRESH, None
            db = (det["x1"], det["y1"], det["x2"], det["y2"])
            for tid, track in self._tracks.items():
                if track["label"] != det["label"] or tid in assigned:
                    continue
                iou = self._iou(db, track["box"])
                if iou > best_iou:
                    best_iou, best_id = iou, tid
            if best_id is not None:
                self._tracks[best_id].update({"box": db, "miss": 0})
                assigned.add(best_id)
                det["track_id"] = best_id
            else:
                nid = self._next_id; self._next_id += 1
                self._tracks[nid] = {"label": det["label"], "box": db, "miss": 0}
                assigned.add(nid)
                det["track_id"] = nid
            result.append(det)
        for tid in [t for t, v in self._tracks.items() if v["miss"] > self._MAX_MISS]:
            del self._tracks[tid]
        return result

    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        iw  = max(0, ix2-ix1); ih  = max(0, iy2-iy1)
        inter = iw * ih
        if inter == 0: return 0.0
        ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0.0


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 1 – OBJECT DETECTION
# ═════════════════════════════════════════════════════════════════════════════
class ObjectDetectionService:
    _L = 0.33; _R = 0.67
    _NEAR_AREA = 0.10; _MID_AREA = 0.01   # lower = catches far-away objects
    _HAZARDS   = {"car","truck","bus","motorcycle","bicycle","knife",
                  "scissors","fire hydrant","train","person"}
    _REF_HEIGHT_PX = 180   # calibrated for 480p (person at ~1m ≈ 180px tall)
    _REF_DIST_M    = 1.0

    def __init__(self):
        self.model         = None
        self.cap           = None
        self.running       = False
        self._thread       = None
        self._frame_lock   = threading.Lock()
        self._latest_frame = None
        self._alert_cache  = defaultdict(dict)
        self._tracker      = _SimpleTracker()
        self._sr_active    = False
        self._sr_thread    = None
        self._recognizer   = sr.Recognizer()
        self._last_alert   = {"id": 0, "message": ""}

    def start(self) -> dict:
        if self.running:
            return {"status": "already_running"}
        if not YOLO_AVAILABLE:
            return {"status": "error", "message": "ultralytics not installed"}
        if self.model is None:
            try:
                self.model = YOLO(YOLO_MODEL)
            except Exception as exc:
                speak("Detection model failed to load.")
                return {"status": "error", "message": f"YOLO load failed: {exc}"}
        self.cap = open_camera(0)
        if self.cap is None:
            speak("Cannot open camera. Check your webcam.")
            return {"status": "error",
                    "message": "Camera could not be opened. Check webcam & close other apps."}
        self._alert_cache.clear()
        self._tracker = _SimpleTracker()
        self.running  = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name="YOLO")
        self._thread.start()
        self._launch_sr()
        speak("Object detection started.")
        return {"status": "started"}

    def stop(self) -> dict:
        self.running    = False
        self._sr_active = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release(); self.cap = None
        with self._frame_lock:
            self._latest_frame = None
        speak("Object detection stopped.")
        return {"status": "stopped"}

    def get_frame(self):
        with self._frame_lock:
            if self._latest_frame is not None:
                return self._latest_frame
        return _PLACEHOLDER

    def get_latest_alert(self):
        return dict(self._last_alert)

    def _estimate_distance(self, box_h, frame_h):
        if box_h <= 0: return None
        ref_px = self._REF_HEIGHT_PX * (frame_h / 480)  # scaled to actual frame height
        dist   = (ref_px * self._REF_DIST_M) / box_h
        return round(max(0.3, min(dist, 20.0)), 1)       # cap at 20m

    def _loop(self):
        fails = 0
        while self.running:
            if self.cap is None:
                break
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fails += 1
                if fails > 40:
                    self.running = False
                    speak("Camera disconnected. Detection stopped.")
                    break
                time.sleep(0.05); continue
            fails = 0
            h, w   = frame.shape[:2]
            f_area = h * w
            try:
                results = self.model(frame, verbose=False,
                                     conf=0.25, iou=0.40, imgsz=416,
                                     agnostic_nms=True, stream=False)[0]
            except Exception as exc:
                log.error("YOLO inference: %s", exc)
                time.sleep(0.05); continue

            raw = []
            for box in results.boxes:
                cls_id = int(box.cls[0]); label = self.model.names[cls_id]
                conf   = float(box.conf[0])
                if conf < CLASS_CONF.get(label, 0.35): continue
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                raw.append({"label":label,"conf":conf,
                             "x1":x1,"y1":y1,"x2":x2,"y2":y2})
            tracked = self._tracker.update(raw)
            canvas  = frame.copy()
            for det in tracked:
                label = det["label"]; conf = det["conf"]
                x1,y1,x2,y2 = det["x1"],det["y1"],det["x2"],det["y2"]
                cx   = (x1+x2)/2/w
                zone = self._zone((x2-x1)*(y2-y1), f_area)
                dire = self._dir(cx)
                fri  = CLASS_FRIENDLY.get(label, label)
                col  = (0,60,230) if label in self._HAZARDS else (0,200,80)
                dist_m   = self._estimate_distance(y2-y1, h)
                dist_str = f"{dist_m}m" if dist_m else ""
                cv2.rectangle(canvas,(x1,y1),(x2,y2),col,2)
                lbl = f"{fri} {conf:.0%} {dist_str}"
                (tw,th),_ = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
                cv2.rectangle(canvas,(x1,max(0,y1-th-8)),(x1+tw+4,y1),col,-1)
                cv2.putText(canvas,lbl,(x1+2,max(th,y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)
                self._alert(det["track_id"], label, fri, dire, zone, dist_m)

            cv2.putText(canvas, f"Objects: {len(tracked)}", (8,28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
            _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with self._frame_lock:
                self._latest_frame = buf.tobytes()
            time.sleep(0.03)

    def _dir(self, cx):
        if cx < self._L: return "on your left"
        if cx > self._R: return "on your right"
        return "in front of you"

    def _zone(self, bbox_area, frame_area):
        r = bbox_area / frame_area
        if r > self._NEAR_AREA: return "nearby"
        if r > self._MID_AREA:  return "ahead"
        return "far"

    def _speech_distance(self, dist_m):
        if dist_m is None:
            return ""
        rounded = int(round(dist_m))
        if abs(dist_m - rounded) < 0.15:
            unit = "meter" if rounded == 1 else "meters"
            return f"{rounded} {unit} away"
        return f"{dist_m:.1f} meters away"

    def _alert(self, track_id, label, friendly, direction, zone, dist_m):
        cd  = CLASS_COOLDOWN.get(label, DEFAULT_COOLDOWN)
        now = time.time()
        key = f"{label}:{track_id}"
        if now - self._alert_cache[key].get(direction, 0) < cd:
            return
        self._alert_cache[key][direction] = now

        subject = "Person" if label == "person" else friendly.capitalize()
        distance = self._speech_distance(dist_m)
        msg = f"{subject} {direction}"
        if distance:
            msg = f"{msg}, {distance}"
        self._last_alert = {"id": int(now * 1000), "message": msg}
        speak(msg)

    def _launch_sr(self):
        self._sr_active = True
        self._sr_thread = threading.Thread(target=self._sr_loop, daemon=True, name="SR")
        self._sr_thread.start()

    def _sr_loop(self):
        try:
            with sr.Microphone() as src:
                self._recognizer.adjust_for_ambient_noise(src, duration=1.5)
                while self._sr_active and self.running:
                    try:
                        audio = self._recognizer.listen(src, timeout=3, phrase_time_limit=5)
                        heard = self._recognizer.recognize_google(audio).lower()
                        if any(g in heard for g in ("hi","hello","hey","namaste")):
                            speak("Someone is greeting you")
                    except (sr.WaitTimeoutError, sr.UnknownValueError): pass
                    except Exception as exc: log.debug("SR: %s", exc)
        except Exception as exc:
            log.warning("Mic unavailable: %s", exc)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 2 – NAVIGATION
# ═════════════════════════════════════════════════════════════════════════════
class NavigationService:
    NOMINATIM = "https://nominatim.openstreetmap.org/search"
    OSRM      = "https://router.project-osrm.org/route/v1/foot"
    UA        = {"User-Agent": "SenseSync/7.0"}

    def start_navigation(self, destination, start_lat, start_lon) -> dict:
        if start_lat is None or start_lon is None:
            return {"status": "error", "message": "GPS location not provided"}
        dest = self._geocode(destination)
        if not dest:
            return {"status": "error", "message": f"Cannot find: {destination}"}
        d_lon, d_lat = dest
        steps = self._route(start_lat, start_lon, d_lat, d_lon)
        if not steps:
            return {"status": "error", "message": "Route calculation failed"}
        threading.Thread(target=self._speak_steps, args=(steps,), daemon=True).start()
        return {"status": "ok", "destination": destination, "steps": steps}

    def _geocode(self, query):
        try:
            r = requests.get(self.NOMINATIM,
                             params={"q":query,"format":"json","limit":1},
                             headers=self.UA, timeout=10)
            d = r.json()
            if d: return float(d[0]["lon"]), float(d[0]["lat"])
        except Exception as exc: log.error("Geocode: %s", exc)
        return None

    def _route(self, s_lat, s_lon, d_lat, d_lon):
        return self._osrm(s_lat, s_lon, d_lon, d_lat)

    def _osrm(self, s_lat, s_lon, d_lon, d_lat):
        try:
            r = requests.get(f"{self.OSRM}/{s_lon},{s_lat};{d_lon},{d_lat}",
                             params={"steps":"true","annotations":"false"},
                             headers=self.UA, timeout=12)
            steps = []
            for leg in r.json()["routes"][0]["legs"]:
                for step in leg["steps"]:
                    m    = step.get("maneuver",{})
                    inst = self._phrase(m.get("type",""),m.get("modifier",""),
                                       round(step.get("distance",0)),step.get("name",""))
                    if inst: steps.append(inst)
            return steps or None
        except Exception as exc: log.error("OSRM: %s",exc); return None

    @staticmethod
    def _phrase(m_type, mod, dist, road) -> str:
        r = f" onto {road}" if road else ""
        d = f" for {dist} metres" if dist > 5 else ""
        match m_type:
            case "depart":              return f"Head {mod}{r}{d}"
            case "turn":                return f"Turn {mod}{r}{d}"
            case "arrive":              return "You have arrived at your destination"
            case "continue"|"new name": return f"Continue{r}{d}"
            case "roundabout"|"rotary": return f"Enter the roundabout{r}"
            case "fork":                return f"Keep {mod} at the fork{r}"
            case _:                     return f"{m_type.replace('-',' ').capitalize()}{r}{d}"

    def _speak_steps(self, steps):
        for step in steps:
            if step: speak(step)
            time.sleep(4)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 3 – OCR
# ═════════════════════════════════════════════════════════════════════════════
class OCRService:
    def read_image(self, image_bytes: bytes) -> dict:
        if not TESSERACT_AVAILABLE:
            return {"status": "error", "message": "pytesseract not installed"}
        try:
            pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            pre = self._preprocess(pil)
            txt = pytesseract.image_to_string(pre, config="--oem 3 --psm 3").strip()
            if not txt:
                return {"status":"ok","text":"","message":"No text detected."}
            speak(txt)
            return {"status":"ok","text":txt}
        except Exception as exc:
            return {"status":"error","message":str(exc)}

    def read_text(self, text: str) -> dict:
        t = text.strip()
        if not t: return {"status":"error","message":"Empty text"}
        speak(t)
        return {"status":"ok","text":t}

    def _preprocess(self, img: Image.Image) -> Image.Image:
        gray  = img.convert("L")
        w,h   = gray.size
        scale = max(1.0, 2400/max(w,h))
        if scale > 1.05:
            gray = gray.resize((int(w*scale),int(h*scale)), Image.LANCZOS)
        gray = ImageEnhance.Contrast(gray).enhance(2.2)
        gray = gray.filter(ImageFilter.SHARPEN)
        arr  = np.array(gray)
        thr  = cv2.adaptiveThreshold(arr,255,
               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,10)
        return Image.fromarray(thr)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 4 – FACE RECOGNITION
# ═════════════════════════════════════════════════════════════════════════════
class FaceRecognitionService:
    _DIST_THRESHOLD   = 0.45
    _COOLDOWN_KNOWN   = 5.0
    _COOLDOWN_UNKNOWN = 8.0
    _REC_MODEL        = "hog"
    _SKIP_FRAMES      = 3
    _FACE_REF_PX      = 130
    _FACE_REF_DIST_M  = 1.0

    def __init__(self):
        if not FACE_RECOGNITION_AVAILABLE:
            self._available = False
            return
        self._available    = True
        self._encodings    = []
        self._metadata     = []
        self._data_lock    = threading.Lock()
        self.cap           = None
        self.running       = False
        self._cam_thread   = None
        self._frame_lock   = threading.Lock()
        self._latest_frame = None
        self._alert_cache  = {}
        self._load_faces()

    def register_face(self, name, relation, image_bytes, filename="") -> dict:
        if not self._available:
            return {"status":"error","message":"face_recognition not installed"}
        try:
            pil_img   = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_np    = np.array(pil_img)
            locations = face_recognition.face_locations(img_np, model="hog")
            encodings = face_recognition.face_encodings(img_np, locations)
            if not encodings:
                return {"status":"error",
                        "message":"No face detected. Use a clear, front-facing photo."}
            safe_name = "".join(c if c.isalnum() else "_" for c in name.lower())
            ts  = int(time.time())
            ext = os.path.splitext(filename)[1] if filename else ".jpg"
            ext = ext if ext.lower() in (".jpg",".jpeg",".png",".webp") else ".jpg"
            img_path = os.path.join(FACES_DIR, f"{safe_name}_{ts}{ext}")
            pil_img.save(img_path, quality=95)
            records = self._read_json()
            updated = False
            for rec in records:
                if rec["name"].lower() == name.lower():
                    old = rec.get("image_path","")
                    if old and os.path.exists(old) and old != img_path:
                        try: os.remove(old)
                        except: pass
                    rec.update({"relation":relation,"image_path":img_path,
                                "encoding":encodings[0].tolist()})
                    updated = True; break
            if not updated:
                records.append({"name":name,"relation":relation,
                                "image_path":img_path,"encoding":encodings[0].tolist()})
            self._write_json(records)
            self._load_faces()
            action = "updated" if updated else "registered"
            speak(f"{name} has been {action}.")
            return {"status":"ok","message":f"{name} {action} as {relation}",
                    "image_path":img_path}
        except Exception as exc:
            return {"status":"error","message":str(exc)}

    def list_faces(self) -> dict:
        records = self._read_json()
        members = [{"name":r["name"],"relation":r["relation"],
                    "image_path":r.get("image_path","")} for r in records]
        return {"status":"ok","count":len(members),"members":members}

    def start_recognition(self) -> dict:
        if not self._available:
            speak("Face recognition library not installed.")
            return {"status":"error","message":"face_recognition not installed"}
        if self.running:
            return {"status":"already_running"}
        self.cap = open_camera(0)
        if self.cap is None:
            speak("Cannot open camera for face recognition.")
            return {"status":"error","message":"Cannot open camera"}
        self.running     = True
        self._cam_thread = threading.Thread(
            target=self._recognition_loop, daemon=True, name="FaceRec")
        self._cam_thread.start()
        speak("Face recognition started. I will announce who I see.")
        return {"status":"started"}

    def stop_recognition(self) -> dict:
        self.running = False
        time.sleep(0.2)
        if self.cap:
            self.cap.release(); self.cap = None
        with self._frame_lock:
            self._latest_frame = None
        speak("Face recognition stopped.")
        return {"status":"stopped"}

    def get_frame(self):
        with self._frame_lock:
            if self._latest_frame is not None:
                return self._latest_frame
        return _PLACEHOLDER

    def _recognition_loop(self):
        if not self._available: return
        frame_n = 0; fail_count = 0; last_annotations = []
        while self.running:
            if self.cap is None: break
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count > 40:
                    self.running = False; speak("Camera disconnected"); break
                time.sleep(0.04); continue
            fail_count = 0; frame_n += 1
            h, w = frame.shape[:2]
            if frame_n % self._SKIP_FRAMES == 0:
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                small = cv2.resize(rgb, (0,0), fx=0.5, fy=0.5)
                sh, sw = small.shape[:2]
                locations = face_recognition.face_locations(small, model=self._REC_MODEL)
                encodings = face_recognition.face_encodings(small, locations)
                last_annotations = []
                for (top,right,bottom,left), enc in zip(locations, encodings):
                    top    = int(top*h/sh); right = int(right*w/sw)
                    bottom = int(bottom*h/sh); left = int(left*w/sw)
                    name, relation, dist_score = self._identify(enc)
                    face_width_px  = right - left
                    est_dist_m     = self._estimate_distance(face_width_px)
                    face_cx        = (left+right)/2/w
                    direction      = self._direction(face_cx)
                    last_annotations.append({
                        "top":top,"right":right,"bottom":bottom,"left":left,
                        "name":name,"relation":relation,"dist_score":dist_score,
                        "distance_m":est_dist_m,"direction":direction
                    })
                    self._announce(name, relation, est_dist_m, direction)
            canvas = frame.copy()
            for ann in last_annotations:
                t,r,b,l = ann["top"],ann["right"],ann["bottom"],ann["left"]
                nm,rel,dm = ann["name"],ann["relation"],ann["distance_m"]
                is_known = nm is not None
                color    = (0,200,70) if is_known else (20,20,210)
                cv2.rectangle(canvas,(l,t),(r,b),color,2)
                banner_h = 44 if (is_known and rel) else 26
                cv2.rectangle(canvas,(l,b-banner_h),(r,b),color,cv2.FILLED)
                cv2.putText(canvas, nm if is_known else "Unknown",
                            (l+4,b-banner_h+16),cv2.FONT_HERSHEY_DUPLEX,0.58,(255,255,255),1)
                if is_known and rel:
                    cv2.putText(canvas,rel,(l+4,b-5),cv2.FONT_HERSHEY_SIMPLEX,0.46,(255,255,255),1)
                cv2.putText(canvas,f"{dm:.1f}m",(l,t-8),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
            cv2.putText(canvas,f"Faces: {len(last_annotations)}",(8,28),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,(220,220,220),2)
            _, buf = cv2.imencode(".jpg",canvas,[cv2.IMWRITE_JPEG_QUALITY,87])
            with self._frame_lock:
                self._latest_frame = buf.tobytes()

    def _identify(self, enc):
        with self._data_lock:
            if not self._encodings: return None,None,None
            distances = face_recognition.face_distance(self._encodings, enc)
            idx  = int(np.argmin(distances)); best = float(distances[idx])
            if best < self._DIST_THRESHOLD:
                m = self._metadata[idx]; return m["name"],m["relation"],best
        return None,None,None

    def _estimate_distance(self, face_width_px):
        if face_width_px <= 0: return 2.0
        dist = (self._FACE_REF_PX * self._FACE_REF_DIST_M) / face_width_px
        return round(max(0.3, min(dist, 10.0)), 1)

    @staticmethod
    def _direction(cx):
        if cx < 0.33: return "to your left"
        if cx > 0.67: return "to your right"
        return "in front of you"

    def _announce(self, name, relation, distance_m, direction):
        key = name if name else "__unknown__"
        now = time.time()
        cd  = self._COOLDOWN_KNOWN if name else self._COOLDOWN_UNKNOWN
        if now - self._alert_cache.get(key, 0) < cd: return
        self._alert_cache[key] = now
        dist_str = f"{distance_m:.1f} metre{'s' if distance_m!=1.0 else ''}"
        if name:
            rel_lower = (relation or "").lower()
            article   = "an" if rel_lower[:1] in "aeiou" else "your"
            msg = f"{article.capitalize()} {rel_lower} is {dist_str} {direction}"
        else:
            msg = f"Unknown person detected {direction}"
        speak(msg)

    def _load_faces(self):
        if not self._available: return
        data = self._read_json()
        with self._data_lock:
            self._encodings = [np.array(d["encoding"]) for d in data]
            self._metadata  = [{"name":d["name"],"relation":d["relation"]} for d in data]
        log.info("Loaded %d face(s)", len(self._encodings))

    def _read_json(self):
        if not os.path.exists(FACES_JSON): return []
        try:
            with open(FACES_JSON,"r",encoding="utf-8") as f: return json.load(f)
        except Exception: return []

    def _write_json(self, data):
        with open(FACES_JSON,"w",encoding="utf-8") as f: json.dump(data,f,indent=2)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 5 – GESTURE / SIGN LANGUAGE DETECTION
# Uses MediaPipe Hands directly. Rule-based finger classifier.
# No .npy files, no cvzone dependency required.
# ═════════════════════════════════════════════════════════════════════════════
GESTURE_CD  = 3.0   # seconds between repeating same gesture
HOLD_FRAMES = 10    # slightly higher for saved-template stability
GESTURE_MATCH_THRESHOLD = 0.30
GESTURE_FRIENDLY = {
    "EMERGENCY": "Emergency",
    "GOODBYE": "Goodbye",
    "HELP": "Help",
    "HI": "Hi",
    "ILOVEYOU": "I love you",
    "NO": "No",
    "PAIN": "Pain",
    "PLEASE": "Please",
    "STOP": "Stop",
    "THANKYOU": "Thank you",
    "WATER": "Water",
    "YES": "Yes",
}

class _GestureTemplateDB:
    """Template matcher backed only by saved gestures/*.npy files."""

    def __init__(self, gestures_dir):
        self.gestures_dir = gestures_dir
        self.labels = []
        self.samples = []
        self.reload()

    def reload(self):
        self.labels = []
        self.samples = []
        if not os.path.exists(self.gestures_dir):
            return
        for fname in sorted(os.listdir(self.gestures_dir)):
            if not fname.lower().endswith(".npy"):
                continue
            label = os.path.splitext(fname)[0].upper()
            path = os.path.join(self.gestures_dir, fname)
            try:
                data = np.load(path)
                if data.ndim == 1:
                    data = data[np.newaxis, :]
                self.labels.append(label)
                self.samples.append(data.astype(np.float32))
            except Exception as exc:
                log.warning("Gesture template skipped %s: %s", fname, exc)

    def match(self, flat_lm):
        if not self.labels:
            return None, float("inf")
        query = self._normalise(flat_lm)
        best_label = None
        best_dist = float("inf")
        for label, samples in zip(self.labels, self.samples):
            for sample in samples:
                dist = float(np.linalg.norm(query - self._normalise(sample)))
                if dist < best_dist:
                    best_label = label
                    best_dist = dist
        return best_label, best_dist

    @staticmethod
    def _normalise(flat_lm):
        pts = np.asarray(flat_lm, dtype=np.float32).reshape(21, 3).copy()
        pts -= pts[0]
        scale = float(np.max(np.linalg.norm(pts, axis=1)))
        if scale > 1e-6:
            pts /= scale
        return pts.reshape(-1)


def _friendly_gesture_name(label):
    if not label:
        return ""
    key = str(label).upper()
    return GESTURE_FRIENDLY.get(key, key.replace("_", " ").title())


class GestureService:
    """
    MJPEG sign-language detection using MediaPipe Hands.
    Falls back to raw camera stream if MediaPipe unavailable.
    """

    def __init__(self):
        self.cap           = None
        self.running       = False
        self._thread       = None
        self._frame_lock   = threading.Lock()
        self._latest_frame = None
        self._hold_label   = None
        self._hold_count   = 0
        self._last_spoken  = ""
        self._last_time    = 0.0
        self._last_score   = None
        self._mp_hands     = None
        self._mp_draw      = None
        self._mp_available = False
        self._gesture_db   = _GestureTemplateDB(GESTURES_DIR)
        self._init_mediapipe()

    def _init_mediapipe(self):
        try:
            # Close any previous instance to avoid resource leaks
            if self._mp_hands is not None:
                try:
                    self._mp_hands.close()
                except Exception:
                    pass
                self._mp_hands = None

            import mediapipe as mp
            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,   # lower = detects hands further away
                min_tracking_confidence=0.4,
                model_complexity=0,             # lightest model, lowest CPU load
            )
            self._mp_draw    = mp.solutions.drawing_utils
            self._mp_styles  = mp.solutions.drawing_styles
            self._mp_available = True
            log.info("GestureService: MediaPipe Hands ready")
        except Exception as exc:
            log.warning("GestureService: MediaPipe unavailable – %s", exc)
            self._mp_available = False

    def start(self) -> dict:
        if self.running:
            return {"status": "already_running"}
        # Always re-initialize MediaPipe on start to recover from any previous failure
        self._init_mediapipe()
        self._gesture_db.reload()
        self.cap = open_camera(0)
        if self.cap is None:
            speak("Cannot open camera for sign detection.")
            return {"status": "error", "message": "Cannot open camera"}
        self.running      = True
        self._hold_label  = None
        self._hold_count  = 0
        self._last_spoken = ""
        self._last_time   = 0.0
        self._last_score  = None
        self._thread = threading.Thread(target=self._loop, daemon=True, name="Gesture")
        self._thread.start()
        gestures = list(self._gesture_db.labels)
        if self._mp_available:
            speak("Sign language detection started. Show your hand to the camera.")
        else:
            speak("Sign language detection started. MediaPipe not available. Camera is streaming.")
        return {"status": "started", "gestures": gestures,
                "mediapipe": self._mp_available}

    def stop(self) -> dict:
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release(); self.cap = None
        with self._frame_lock:
            self._latest_frame = None
        speak("Sign language detection stopped.")
        return {"status": "stopped"}

    def get_frame(self):
        with self._frame_lock:
            if self._latest_frame is not None:
                return self._latest_frame
        return _PLACEHOLDER

    def _loop(self):
        fails = 0
        while self.running:
            if self.cap is None: break
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fails += 1
                if fails > 40:
                    self.running = False
                    speak("Camera disconnected. Sign detection stopped.")
                    break
                time.sleep(0.04); continue
            fails = 0
            frame = cv2.flip(frame, 1)
            h_f, w_f = frame.shape[:2]
            detected = None
            match_score = None

            if self._mp_available and self._mp_hands is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    results = self._mp_hands.process(rgb)
                    rgb.flags.writeable = True

                    if results.multi_hand_landmarks:
                        hand_lm = results.multi_hand_landmarks[0]

                        # Draw landmarks
                        try:
                            import mediapipe as mp
                            self._mp_draw.draw_landmarks(
                                frame, hand_lm,
                                mp.solutions.hands.HAND_CONNECTIONS,
                                self._mp_draw.DrawingSpec(color=(0,200,0), thickness=2, circle_radius=3),
                                self._mp_draw.DrawingSpec(color=(0,80,255), thickness=2),
                            )
                        except Exception:
                            pass

                        lm_norm = [(lm.x, lm.y, lm.z) for lm in hand_lm.landmark]
                        flat_lm = np.asarray(lm_norm, dtype=np.float32).reshape(-1)

                        # Bounding box
                        xs = [int(lm.x * w_f) for lm in hand_lm.landmark]
                        ys = [int(lm.y * h_f) for lm in hand_lm.landmark]
                        pad = 20
                        x1 = max(0, min(xs)-pad); y1 = max(0, min(ys)-pad)
                        x2 = min(w_f, max(xs)+pad); y2 = min(h_f, max(ys)+pad)
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,212,80), 2)

                        if self._gesture_db.labels:
                            label, dist = self._gesture_db.match(flat_lm)
                            if dist <= GESTURE_MATCH_THRESHOLD:
                                detected = label
                                match_score = dist

                        # Hold-to-confirm
                        if detected == self._hold_label:
                            self._hold_count += 1
                        else:
                            self._hold_label = detected
                            self._hold_count = 1

                        if self._hold_count >= HOLD_FRAMES and detected:
                            self._confirm(detected)

                        # Label on frame
                        disp  = _friendly_gesture_name(detected) if detected else "..."
                        color = (0,212,80) if detected else (180,180,180)
                        cv2.putText(frame, disp, (x1, max(y1-14, 24)),
                                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,0,0), 4)
                        cv2.putText(frame, disp, (x1, max(y1-14, 24)),
                                    cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)

                        # Confidence bar
                        pct   = min(self._hold_count / HOLD_FRAMES, 1.0)
                        bar_w = int((x2-x1) * pct)
                        cv2.rectangle(frame, (x1, y2+4), (x2, y2+12), (60,60,60), -1)
                        cv2.rectangle(frame, (x1, y2+4), (x1+bar_w, y2+12), (0,212,80), -1)
                        if match_score is not None:
                            conf = max(0, int((1 - match_score / GESTURE_MATCH_THRESHOLD) * 100))
                            cv2.putText(frame, f"Match {conf}%", (x1, min(h_f - 16, y2 + 32)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                    else:
                        self._hold_label  = None
                        self._hold_count  = 0
                        cv2.putText(frame, "Show hand to camera", (10, 44),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 3)
                        cv2.putText(frame, "Show hand to camera", (10, 44),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (80,80,255), 2)

                except Exception as exc:
                    log.debug("MediaPipe gesture error: %s", exc)
            else:
                cv2.putText(frame, "Install: pip install mediapipe", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80,80,255), 2)

            self._last_score = match_score

            # Last spoken label
            if self._last_spoken:
                label_txt = f"Detected: {self._last_spoken}"
                cv2.putText(frame, label_txt, (8, h_f-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 4)
                cv2.putText(frame, label_txt, (8, h_f-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,212,80), 2)

            # Status bar
            if not self._mp_available:
                status = "MediaPipe: OFF"
            elif self._gesture_db.labels:
                status = f"MediaPipe: ON | Gestures: {len(self._gesture_db.labels)}"
            else:
                status = "MediaPipe: ON | No saved gestures"
            cv2.putText(frame, status, (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 2)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with self._frame_lock:
                self._latest_frame = buf.tobytes()
            time.sleep(0.03)

    def _confirm(self, label: str):
        now = time.time()
        if label == self._last_spoken and (now - self._last_time) < GESTURE_CD:
            return
        self._last_spoken = label
        self._last_time   = now
        # NOTE: intentionally NOT resetting self._hold_count here (v8 fix)
        friendly = _friendly_gesture_name(label)
        speak(friendly)
        log.info("Gesture: %s", friendly)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 6 – SPEECH TO TEXT
# ═════════════════════════════════════════════════════════════════════════════
class SpeechToTextService:
    def __init__(self):
        self._recognizer = sr.Recognizer()
        self._recognizer.pause_threshold         = 0.8
        self._recognizer.dynamic_energy_threshold = True
        self._continuous_active = False
        self._continuous_thread = None
        self._latest_text = ""
        self._text_lock   = threading.Lock()

    def start_continuous(self) -> dict:
        if self._continuous_active:
            return {"status":"already_running"}
        self._continuous_active = True
        self._latest_text = ""
        self._continuous_thread = threading.Thread(
            target=self._continuous_loop, daemon=True, name="ContinuousSTT")
        self._continuous_thread.start()
        return {"status":"started"}

    def stop_continuous(self) -> dict:
        self._continuous_active = False
        time.sleep(0.2)
        return {"status":"stopped"}

    def get_latest_text(self) -> str:
        with self._text_lock:
            return self._latest_text

    def _continuous_loop(self):
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=1.0)
                while self._continuous_active:
                    try:
                        audio = self._recognizer.listen(source, timeout=3, phrase_time_limit=5)
                        text  = self._recognizer.recognize_google(audio)
                        with self._text_lock:
                            self._latest_text = (self._latest_text + " " + text).strip()
                    except sr.WaitTimeoutError: continue
                    except sr.UnknownValueError: continue
                    except Exception as exc:
                        log.debug("Continuous STT: %s", exc)
                        time.sleep(0.5)
        except Exception as exc:
            log.warning("Continuous STT mic: %s", exc)
            self._continuous_active = False


# ─────────────────────────────────────────────────────────────────────────────
# Singleton instances
# ─────────────────────────────────────────────────────────────────────────────
object_detection_service  = ObjectDetectionService()
navigation_service        = NavigationService()
ocr_service               = OCRService()
face_recognition_service  = FaceRecognitionService()
gesture_service           = GestureService()
stt_service               = SpeechToTextService()
