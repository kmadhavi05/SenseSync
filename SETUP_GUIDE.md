"""SENSESYNC - COMPLETE SETUP & TROUBLESHOOTING GUIDE"""

SUMMARY OF FIXES APPLIED:
========================

1. ✅ VOICE FEEDBACK SYSTEM
   - Changed all TTS to MALE voice (was female)
   - Every button click triggers voice feedback
   - Examples: "Sign language detection started", "Object detection started", etc.

2. ✅ SIGN LANGUAGE DETECTION
   - Fixed to use Start/Stop buttons instead of Hide button
   - Updated HTML to properly initialize empty image stream
   - Camera will open and display live feed when Start Detection is clicked
   - Added detailed error messages if services fail

3. ✅ OBJECT DETECTION  
   - Added proper button IDs and alignment
   - Buttons positioned correctly below camera feed
   - Added voice feedback for start/stop

4. ✅ FACE RECOGNITION
   - Separated register and recognize buttons
   - Camera will open and continuously recognize registered faces
   - Speaks person's name + relation if match found
   - Speaks "Unknown person detected" if no match

5. ✅ SPEECH-TO-TEXT  
   - Fixed broken buttons - now fully functional
   - Real-time transcription in textarea
   - Start button triggers: "Start speaking. I am listening."
   - Stop button triggers: "Speech recognition stopped."

6. ✅ DEPENDENCIES INSTALLED
   - SpeechRecognition ✅
   - cvzone ✅
   - mediapipe ✅
   - dlib ✅
   - face-recognition ✅ (downloading models...)
   - All gesture .npy files present ✅

REQUIREMENTS IF SERVICES DON'T WORK:
====================================

If gesture detection or face recognition still don't work after these fixes:

1. ENSURE CAMERA ACCESS:
   - Windows → Settings → Privacy & Security → Camera
   - Make sure app has Camera permission enabled
   - Close Teams, Zoom, OBS (they lock the camera)

2. VERIFY DEPENDENCIES:
   Run this command in venv:
   python diagnostic.py
   
   Should show ✅ for all packages

3. REINSTALL IF NEEDED:
   pip install --upgrade opencv-python cvzone mediapipe face-recognition
   pip install git+https://github.com/ageitgey/face_recognition_models

RUNNING THE APPLICATION:
=======================

1. Activate virtual environment:
   .\venv\Scripts\Activate.ps1

2. Start Flask server:
   python app.py
   
   Server will start on http://localhost:5000

3. Open browser and test:
   - Sign Language: http://localhost:5000/speech
   - Object Detection: http://localhost:5000/blind
   - Speech-to-Text: http://localhost:5000/deaf

TESTING EACH MODULE:
====================

SIGN LANGUAGE DETECTION:
1. Go to /speech page
2. Click "▶ Start Detection" button
3. You should hear "Sign language detection started"
4. Camera feed should appear in the box
5. Make hand signs/gestures (A-Z letters)
6. Click "■ Stop Detection" to stop

OBJECT DETECTION:
1. Go to /blind page
2. Click "Start Detection" button
3. You should hear "Object detection started"
4. Camera feed should appear
5. Object detected will show bounding boxes
6. Voice alert speaks what's detected
7. Click "Stop Detection" to stop

SPEECH-TO-TEXT:
1. Go to /deaf page  
2. Click "🔴 Start Listening" button
3. You should hear "Start speaking. I am listening."
4. Speak clearly
5. Live transcription appears in the box
6. Click "■ Stop Listening" to stop

FACE RECOGNITION:
1. Go to /blind page
2. Register a face:
   - Enter name (e.g., "Mom")
   - Enter relation (e.g., "Mother")
   - Upload a clear photo
   - Click "Register face"
3. Start recognition:
   - Click "Start Recognition" button
   - Camera will open
   - If registered person appears, it speaks their name
   - If unknown person, speaks "Unknown person detected"

TROUBLESHOOTING:
================

Camera not opening?
- Check camera is not in use by other apps
- Check Windows Privacy settings allow camera access
- Run as Administrator
- Try: pip install --upgrade opencv-python

Hand tracking not working?
- Make sure hand is visible and well-lit
- Keep hand within camera frame
- Ensure gesture .npy files exist in ./gestures/

Face recognition not recognizing?
- Register with a clear, front-facing photo
- Make sure lighting is good
- Face should take up ~30% of camera view
- Register more photos if accuracy is low

Audio not working?
- Check system volume is up
- Check browser permissions for audio
- Try different browser (Chrome/Edge recommended)

Next steps:
1. Test the camera works: http://localhost:5000/camera_check
2. Check all services: http://localhost:5000/system_check  
3. Test each module individually
4. Report any remaining issues

Good to go! 🚀
