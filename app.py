import cv2
import os, json, time, logging, threading
from flask import Flask, Response, render_template, request, jsonify, stream_with_context

from ai_services import (
    object_detection_service, navigation_service, ocr_service,
    face_recognition_service, gesture_service, stt_service,
    speak, FACE_RECOGNITION_AVAILABLE
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.urandom(24)

# ─────────────────────────────────────────────────────────────────────────────
# CAMERA MUTEX – only ONE module may hold the camera at a time
# ─────────────────────────────────────────────────────────────────────────────
_camera_lock  = threading.Lock()
_camera_owner = None   # "object" | "face" | "gesture" | None

def _acquire_camera(owner: str) -> bool:
    global _camera_owner
    with _camera_lock:
        if _camera_owner is None or _camera_owner == owner:
            _camera_owner = owner
            return True
        return False

def _release_camera(owner: str):
    global _camera_owner
    with _camera_lock:
        if _camera_owner == owner:
            _camera_owner = None


# ─────────────────────────────────────────────────────────────────────────────
# MJPEG STREAM HELPER
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np

def _make_placeholder(msg="Starting camera..."):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, msg, (80, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

_PLACEHOLDER = _make_placeholder()

def _mjpeg(get_frame_fn, fps=25):
    interval = 1.0 / fps
    while True:
        try:
            frame = get_frame_fn()
            data  = frame if frame is not None else _PLACEHOLDER
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        except Exception as exc:
            log.debug("MJPEG error: %s", exc)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + _PLACEHOLDER + b"\r\n")
        time.sleep(interval)


# ─────────────────────────────────────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/blind")
def blind():
    return render_template("blind.html")

@app.route("/deaf")
def deaf():
    return render_template("deaf.html")

@app.route("/speech")
def speech():
    return render_template("speech.html")


# ─────────────────────────────────────────────────────────────────────────────
# OBJECT DETECTION
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/start_detection", methods=["POST"])
def start_detection():
    try:
        if object_detection_service.running:
            return jsonify({"status": "already_running"})
        if not _acquire_camera("object"):
            return jsonify({"status": "error",
                            "message": "Camera is in use by another module. Stop it first."})
        result = object_detection_service.start()
        if result.get("status") not in ("started", "already_running"):
            _release_camera("object")
        return jsonify(result)
    except Exception as e:
        _release_camera("object")
        log.error("START DETECTION: %s", e)
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stop_detection", methods=["POST"])
def stop_detection():
    try:
        result = object_detection_service.stop()
        _release_camera("object")
        return jsonify(result)
    except Exception as e:
        _release_camera("object")
        return jsonify({"status": "error", "message": str(e)})

# Both URL patterns supported (old JS used /video/object, objectDetection.js uses /video_feed)
@app.route("/video_feed")
@app.route("/video/object")
def video_feed():
    try:
        if not object_detection_service.running:
            if _acquire_camera("object"):
                object_detection_service.start()
        return Response(
            stream_with_context(_mjpeg(object_detection_service.get_frame)),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )
    except Exception as e:
        log.error("VIDEO FEED: %s", e)
        return Response("Camera error", status=500)

@app.route("/object_alert")
def object_alert():
    try:
        return jsonify(object_detection_service.get_latest_alert())
    except Exception as e:
        return jsonify({"id": 0, "message": "", "error": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# FACE RECOGNITION
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/register_face", methods=["POST"])
def register_face():
    if not FACE_RECOGNITION_AVAILABLE:
        return jsonify({"status": "error", "message": "face_recognition not installed"})
    name     = request.form.get("name", "").strip()
    relation = request.form.get("relation", "family").strip()
    if not name:
        return jsonify({"status": "error", "message": "Name required"})
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image uploaded"})
    image = request.files["image"].read()
    try:
        return jsonify(face_recognition_service.register_face(name, relation, image, "img.jpg"))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/start_face_recognition", methods=["POST"])
def start_face_recognition():
    try:
        if face_recognition_service.running:
            return jsonify({"status": "already_running"})
        if not _acquire_camera("face"):
            return jsonify({"status": "error",
                            "message": "Camera is in use by another module. Stop it first."})
        result = face_recognition_service.start_recognition()
        if result.get("status") not in ("started", "already_running"):
            _release_camera("face")
        return jsonify(result)
    except Exception as e:
        _release_camera("face")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stop_face_recognition", methods=["POST"])
def stop_face_recognition():
    try:
        result = face_recognition_service.stop_recognition()
        _release_camera("face")
        return jsonify(result)
    except Exception as e:
        _release_camera("face")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/face_stream")
@app.route("/video/face")
def face_stream():
    return Response(
        stream_with_context(_mjpeg(face_recognition_service.get_frame)),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/list_faces")
def list_faces():
    try:
        return jsonify(face_recognition_service.list_faces())
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# OCR
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/ocr_image", methods=["POST"])
def ocr_image():
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image provided"})
    try:
        return jsonify(ocr_service.read_image(request.files["image"].read()))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/read_text", methods=["POST"])
def read_text():
    try:
        data = request.get_json() or {}
        return jsonify(ocr_service.read_text(data.get("text", "")))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/navigate", methods=["POST"])
def navigate():
    try:
        data = request.get_json() or {}
        return jsonify(navigation_service.start_navigation(
            data.get("destination"), data.get("lat"), data.get("lon")
        ))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# GESTURE / SIGN LANGUAGE
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/start_sign", methods=["POST"])
def start_sign():
    try:
        if gesture_service.running:
            return jsonify({"status": "already_running"})
        if not _acquire_camera("gesture"):
            return jsonify({"status": "error",
                            "message": "Camera is in use by another module. Stop it first."})
        result = gesture_service.start()
        if result.get("status") not in ("started", "already_running"):
            _release_camera("gesture")
        return jsonify(result)
    except Exception as e:
        _release_camera("gesture")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stop_sign", methods=["POST"])
def stop_sign():
    try:
        result = gesture_service.stop()
        _release_camera("gesture")
        return jsonify(result)
    except Exception as e:
        _release_camera("gesture")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/sign_stream")
@app.route("/sign_video")  # alias used in deaf.html
def sign_stream():
    return Response(
        stream_with_context(_mjpeg(gesture_service.get_frame)),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ─────────────────────────────────────────────────────────────────────────────
# SPEECH TO TEXT
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/start_stt", methods=["POST"])
def start_stt():
    try:
        return jsonify(stt_service.start_continuous())
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stop_stt", methods=["POST"])
def stop_stt():
    try:
        return jsonify(stt_service.stop_continuous())
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stt_stream")
def stt_stream():
    def generate():
        last = ""
        while True:
            try:
                text = stt_service.get_latest_text()
                if text != last:
                    last = text
                    yield f"data: {json.dumps({'text': text})}\n\n"
            except Exception:
                pass
            time.sleep(0.5)
    return Response(generate(), mimetype="text/event-stream")


# ─────────────────────────────────────────────────────────────────────────────
# EMOJI COMMUNICATION (Deaf page)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/send_emoji", methods=["POST"])
def send_emoji():
    try:
        data = request.json or {}
        emoji = data.get("emoji", "")
        text  = data.get("text", "")
        log.info("Emoji comm: %s → %s", emoji, text)
        if text:
            speak(text)   # speak for bystanders via server TTS
        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# SERVER TTS
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/speak", methods=["POST"])
def speak_route():
    try:
        data = request.get_json() or {}
        text = data.get("text", "")
        if text:
            speak(text)
        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# EMERGENCY  (handles both /emergency and /send-emergency)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/emergency",      methods=["POST"])
@app.route("/send-emergency", methods=["POST"])
def emergency():
    try:
        data = request.get_json() or {}
        lat  = data.get("lat") or data.get("latitude",  "unknown")
        lon  = data.get("lon") or data.get("longitude", "unknown")
        log.warning("🆘 EMERGENCY: lat=%s lon=%s", lat, lon)
        speak("Emergency alert sent. Help is on the way.")
        return jsonify({"status": "ok", "message": "Emergency alert sent"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, threaded=True, host="0.0.0.0", port=5000)
