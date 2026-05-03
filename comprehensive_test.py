#!/usr/bin/env python3
"""
Comprehensive test script for SenseSync AI Flask application.
Tests all modules: Object Detection, Face Recognition, Speech to Text, Sign Language Detection.
"""

import os
import sys
import time
import json
import requests
import subprocess
import threading
from pathlib import Path

# Test results
test_results = {
    "dependencies": {},
    "object_detection": {},
    "face_recognition": {},
    "speech_to_text": {},
    "sign_language": {},
    "flask_endpoints": {},
    "camera_conflicts": {},
    "overall": {}
}

def log(message, status="INFO"):
    """Log messages with timestamps."""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {status}: {message}")

def test_dependency(name, import_name=None):
    """Test if a dependency can be imported."""
    if import_name is None:
        import_name = name

    try:
        __import__(import_name)
        test_results["dependencies"][name] = "✅ WORKING"
        log(f"{name}: ✅ WORKING")
        return True
    except ImportError as e:
        test_results["dependencies"][name] = f"❌ MISSING: {e}"
        log(f"{name}: ❌ MISSING - {e}", "ERROR")
        return False

def test_all_dependencies():
    """Test all required dependencies."""
    log("Testing dependencies...")

    dependencies = [
        ("flask", "flask"),
        ("opencv", "cv2"),
        ("numpy", "numpy"),
        ("ultralytics", "ultralytics"),
        ("pyttsx3", "pyttsx3"),
        ("speech_recognition", "speech_recognition"),
        ("mediapipe", "mediapipe"),
        ("face_recognition", "face_recognition"),
        ("dlib", "dlib"),
        ("PIL", "PIL"),
        ("cvzone", "cvzone")
    ]

    working = 0
    for name, import_name in dependencies:
        if test_dependency(name, import_name):
            working += 1

    log(f"Dependencies: {working}/{len(dependencies)} working")
    return working == len(dependencies)

def test_flask_app():
    """Test if Flask app can start."""
    log("Testing Flask application startup...")

    try:
        # Import the Flask app
        sys.path.insert(0, os.getcwd())
        from app import app

        # Test app creation
        with app.test_client() as client:
            response = client.get('/')
            if response.status_code == 200:
                test_results["flask_endpoints"]["app_startup"] = "✅ WORKING"
                log("Flask app: ✅ WORKING")
                return True
            else:
                test_results["flask_endpoints"]["app_startup"] = f"❌ FAILED: Status {response.status_code}"
                log(f"Flask app: ❌ FAILED - Status {response.status_code}", "ERROR")
                return False

    except Exception as e:
        test_results["flask_endpoints"]["app_startup"] = f"❌ FAILED: {e}"
        log(f"Flask app: ❌ FAILED - {e}", "ERROR")
        return False

def test_camera_access():
    """Test camera access."""
    log("Testing camera access...")

    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                test_results["camera_conflicts"]["camera_access"] = f"✅ WORKING ({w}x{h})"
                log(f"Camera: ✅ WORKING ({w}x{h})")
                return True
            else:
                test_results["camera_conflicts"]["camera_access"] = "❌ FAILED: Cannot read frames"
                log("Camera: ❌ FAILED - Cannot read frames", "ERROR")
                return False
        else:
            test_results["camera_conflicts"]["camera_access"] = "❌ FAILED: Cannot open camera"
            log("Camera: ❌ FAILED - Cannot open camera", "ERROR")
            return False
    except Exception as e:
        test_results["camera_conflicts"]["camera_access"] = f"❌ FAILED: {e}"
        log(f"Camera: ❌ FAILED - {e}", "ERROR")
        return False

def test_ai_services():
    """Test AI services initialization."""
    log("Testing AI services...")

    try:
        from ai_services import (
            object_detection_service,
            face_recognition_service,
            gesture_service,
            stt_service
        )

        # Test object detection service
        if object_detection_service:
            test_results["object_detection"]["service_init"] = "✅ WORKING"
            log("Object Detection Service: ✅ WORKING")
        else:
            test_results["object_detection"]["service_init"] = "❌ FAILED"
            log("Object Detection Service: ❌ FAILED", "ERROR")

        # Test face recognition service
        if face_recognition_service and face_recognition_service._available:
            test_results["face_recognition"]["service_init"] = "✅ WORKING"
            log("Face Recognition Service: ✅ WORKING")
        else:
            test_results["face_recognition"]["service_init"] = "❌ FAILED"
            log("Face Recognition Service: ❌ FAILED", "ERROR")

        # Test gesture service
        if gesture_service and gesture_service._available:
            test_results["sign_language"]["service_init"] = "✅ WORKING"
            log("Sign Language Service: ✅ WORKING")
        else:
            test_results["sign_language"]["service_init"] = "❌ FAILED"
            log("Sign Language Service: ❌ FAILED", "ERROR")

        # Test STT service
        if stt_service:
            test_results["speech_to_text"]["service_init"] = "✅ WORKING"
            log("Speech to Text Service: ✅ WORKING")
        else:
            test_results["speech_to_text"]["service_init"] = "❌ FAILED"
            log("Speech to Text Service: ❌ FAILED", "ERROR")

    except Exception as e:
        log(f"AI Services test failed: {e}", "ERROR")
        return False

    return True

def test_endpoints():
    """Test Flask endpoints."""
    log("Testing Flask endpoints...")

    try:
        from app import app

        with app.test_client() as client:
            endpoints = [
                ("/", "index"),
                ("/blind", "blind_page"),
                ("/deaf", "deaf_page"),
                ("/speech", "speech_page"),
                ("/camera_check", "camera_check"),
                ("/system_check", "system_check")
            ]

            working = 0
            for endpoint, name in endpoints:
                try:
                    response = client.get(endpoint)
                    if response.status_code == 200:
                        test_results["flask_endpoints"][name] = "✅ WORKING"
                        working += 1
                    else:
                        test_results["flask_endpoints"][name] = f"❌ FAILED: {response.status_code}"
                except Exception as e:
                    test_results["flask_endpoints"][name] = f"❌ FAILED: {e}"

            log(f"Endpoints: {working}/{len(endpoints)} working")
            return working == len(endpoints)

    except Exception as e:
        log(f"Endpoint testing failed: {e}", "ERROR")
        return False

def test_face_recognition_files():
    """Test face recognition file structure."""
    log("Testing face recognition files...")

    try:
        from ai_services import FACES_DIR, FACES_JSON

        # Check faces directory
        if os.path.exists(FACES_DIR):
            test_results["face_recognition"]["faces_dir"] = "✅ EXISTS"
            log("Faces directory: ✅ EXISTS")
        else:
            test_results["face_recognition"]["faces_dir"] = "❌ MISSING"
            log("Faces directory: ❌ MISSING", "ERROR")

        # Check faces.json
        if os.path.exists(FACES_JSON):
            try:
                with open(FACES_JSON, 'r') as f:
                    data = json.load(f)
                test_results["face_recognition"]["faces_json"] = f"✅ EXISTS ({len(data)} faces)"
                log(f"Faces JSON: ✅ EXISTS ({len(data)} faces)")
            except Exception as e:
                test_results["face_recognition"]["faces_json"] = f"❌ INVALID: {e}"
                log(f"Faces JSON: ❌ INVALID - {e}", "ERROR")
        else:
            # Create empty faces.json
            with open(FACES_JSON, 'w') as f:
                json.dump([], f)
            test_results["face_recognition"]["faces_json"] = "✅ CREATED (empty)"
            log("Faces JSON: ✅ CREATED (empty)")

    except Exception as e:
        log(f"Face recognition files test failed: {e}", "ERROR")
        return False

    return True

def test_gesture_files():
    """Test gesture recognition files."""
    log("Testing gesture files...")

    try:
        from ai_services import GESTURES_DIR

        if os.path.exists(GESTURES_DIR):
            npy_files = [f for f in os.listdir(GESTURES_DIR) if f.endswith('.npy')]
            if npy_files:
                test_results["sign_language"]["gesture_files"] = f"✅ EXISTS ({len(npy_files)} files)"
                log(f"Gesture files: ✅ EXISTS ({len(npy_files)} files)")
                return True
            else:
                test_results["sign_language"]["gesture_files"] = "❌ NO .NPY FILES"
                log("Gesture files: ❌ NO .NPY FILES", "ERROR")
                return False
        else:
            test_results["sign_language"]["gesture_files"] = "❌ DIRECTORY MISSING"
            log("Gesture directory: ❌ MISSING", "ERROR")
            return False

    except Exception as e:
        log(f"Gesture files test failed: {e}", "ERROR")
        return False

def generate_report():
    """Generate final test report."""
    print("\n" + "="*80)
    print("SENSESYNC AI PROJECT TEST REPORT")
    print("="*80)

    # Overall status
    all_passed = True
    for category, tests in test_results.items():
        if category != "overall":
            for test_name, result in tests.items():
                if "❌" in result:
                    all_passed = False
                    break
            if not all_passed:
                break

    test_results["overall"]["status"] = "✅ ALL TESTS PASSED" if all_passed else "❌ SOME TESTS FAILED"

    # Print results by category
    categories = [
        ("Dependencies", "dependencies"),
        ("Object Detection", "object_detection"),
        ("Face Recognition", "face_recognition"),
        ("Speech to Text", "speech_to_text"),
        ("Sign Language", "sign_language"),
        ("Flask Endpoints", "flask_endpoints"),
        ("Camera Conflicts", "camera_conflicts"),
        ("Overall Status", "overall")
    ]

    for category_name, category_key in categories:
        print(f"\n{category_name}:")
        print("-" * len(category_name))
        if category_key in test_results:
            for test_name, result in test_results[category_key].items():
                print(f"  {test_name}: {result}")
        else:
            print("  No tests in this category")

    print("\n" + "="*80)

    if all_passed:
        print("🎉 ALL TESTS PASSED! Your SenseSync AI project is ready to run.")
        print("\nTo start the application:")
        print("  python app.py")
        print("\nThen open http://localhost:5000 in your browser.")
    else:
        print("⚠️  SOME TESTS FAILED. Please check the errors above and fix them.")
        print("\nCommon fixes:")
        print("  - Install missing dependencies: pip install -r requirements.txt")
        print("  - Check camera permissions in Windows Settings")
        print("  - Close other applications using the camera (Teams, Zoom, etc.)")
        print("  - Ensure microphone permissions are granted")

    return all_passed

def main():
    """Run all tests."""
    print("SenseSync AI Project - Comprehensive Testing Suite")
    print("="*60)

    # Run all tests
    tests = [
        ("Dependencies", test_all_dependencies),
        ("Flask App", test_flask_app),
        ("Camera Access", test_camera_access),
        ("AI Services", test_ai_services),
        ("Face Recognition Files", test_face_recognition_files),
        ("Gesture Files", test_gesture_files),
        ("Flask Endpoints", test_endpoints)
    ]

    passed = 0
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                log(f"{test_name}: ✅ PASSED")
            else:
                log(f"{test_name}: ❌ FAILED", "ERROR")
        except Exception as e:
            log(f"{test_name}: ❌ ERROR - {e}", "ERROR")

    log(f"\nOverall: {passed}/{len(tests)} test suites passed")

    # Generate final report
    return generate_report()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)