# SenseSync – Bug Fixes README

## Files Changed
Replace the originals with these fixed versions:
- `app.py`
- `blind.js`
- `objectDetection.js`
- `speech.js`
- `faceRecognition.js`

---

## Bug 1 — Buttons Not Speaking (All Pages)

**Root cause:** `window.speechSynthesis.getVoices()` loads *asynchronously* in Chrome/Edge.
The first call returns an empty array, so no voice is selected and the utterance plays
silently (or not at all).

**Fix (all JS files):**
```js
// At top of each file — preload voices before any button is pressed
let _cachedVoices = [];
function _loadVoices() {
  _cachedVoices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
}
if ("speechSynthesis" in window) {
  _loadVoices();
  window.speechSynthesis.onvoiceschanged = _loadVoices;
  setTimeout(_loadVoices, 500);
}
```
Every button now calls `speakBrowser()` **before** the `fetch()` so users hear
feedback instantly with no network wait.

---

## Bug 2 — Object Detection Camera Not Opening / Not Displaying

**Root cause (a):** The `<img id="videoFeed">` element was left with `display:none` by
default and the JS only set `feed.src` but never forced `feed.style.display = "block"`.

**Root cause (b):** The stream container `<div id="obj-stream-container">` was also
`display:none` and was never shown.

**Fix (`objectDetection.js` + `blind.js`):**
```js
if (videoFeed) {
  videoFeed.src = "/video_feed?" + Date.now();  // cache-bust
  videoFeed.style.display  = "block";           // ← this was missing
  videoFeed.style.width    = "100%";
  videoFeed.style.maxWidth = "640px";
}
const container = document.getElementById("obj-stream-container");
if (container) container.style.display = "block";  // ← this was missing
```

**Root cause (c):** YOLO announces objects but the distance text "X metres away" was
already implemented in `ai_services.py` — it just wasn't reaching the user because
the video stream wasn't displaying. No change needed there; fixing display is enough.

Objects detected now speak: *"Person in front of you, 2.3 metres away"* etc.
Cellphone → **"mobile phone"**, water bottle → **"water bottle"** (via `CLASS_FRIENDLY` map).

---

## Bug 3 — URL Route Mismatch (Face Recognition)

**Root cause:** `app.py` originally registered routes with **hyphens** (`/register-face`,
`/recognize-face`, `/stop-face`) while `blind.js` called **underscore** URLs
(`/register_face`, `/start_face_recognition`, `/stop_face_recognition`).
This caused all face recognition API calls to 404.

**Fix (`app.py`):** Primary routes now use underscores. Legacy hyphenated aliases kept
for `faceRecognition.js` backward compatibility:
```
/register_face          (POST) — primary
/start_face_recognition (POST) — primary  
/stop_face_recognition  (POST) — primary
/face_stream            (GET)  — primary
/register-face          (POST) — alias → register_face
/recognize-face         (POST) — alias → start_face_recognition
/stop-face              (POST) — alias → stop_face_recognition
/send-emergency         (POST) — alias → emergency (main.js uses this)
```

**Fix (`faceRecognition.js`):** Updated all `fetch()` calls to use underscore URLs.

---

## Bug 4 — Sign Language Webcam Not Displaying

**Root cause:** `speech.js` showed the `<img id="signFeed">` element using
`show(id)` which sets `display: ""` (empty string). For `<img>` tags this does NOT
make them visible — you need `display: "block"`.

**Fix (`speech.js`):**
```js
feed.style.display = "block";  // not show() which sets display:""
```
Also: the stream container `<div id="sign-stream-container">` was never shown.

**Note on gesture detection:** If gestures aren't being detected, it means the
`gestures/` folder has no `.npy` files. Run this once:
```
python setup_gestures.py
```
This captures 12 starter gestures (HELP, YES, NO, STOP, etc.) and saves them as
`.npy` files that the GestureService uses for matching.

---

## Bug 5 — Sign Language Gestures Not Detected

**Root cause:** `GestureService` uses `cvzone.HandTrackingModule.HandDetector`
which requires mediapipe. On newer mediapipe (≥ 0.10), `mediapipe.solutions`
was removed, breaking cvzone.

**Fix:** `ai_services.py` already includes `_patch_mediapipe()` shim at the top.
Ensure it runs before any cvzone import (it does, as long as you import from
`ai_services` not directly from `cvzone`).

If gestures still don't detect after running `setup_gestures.py`, check:
```
python diagnostic.py
```
and look for `CVZONE_AVAILABLE: YES` and gesture `.npy` files in `gestures/`.

---

## Quick Checklist

```
[ ] Replace app.py, blind.js, objectDetection.js, speech.js, faceRecognition.js
[ ] Run: python setup_gestures.py   (captures gesture .npy files)
[ ] Run: python diagnostic.py       (verify all dependencies)
[ ] Start Flask: python app.py
[ ] Open browser → http://localhost:5000/blind
[ ] Press "Start Object Detection" — you should hear "Starting object detection"
    immediately, then see the webcam with bounding boxes and hear distance alerts
[ ] Press "Start Face Recognition" — camera opens, registered faces announced
[ ] On /speech page → "Start Sign Language" — webcam shows, gestures detected
```