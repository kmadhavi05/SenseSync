#!/usr/bin/env python3
"""
SenseSync AI Web App - Quick Start Script
=========================================

This script starts the Flask application with all AI modules ready.
"""

import os
import sys
import webbrowser
import time
import subprocess

def main():
    print("SenseSync AI Web App - Starting...")
    print("=" * 50)

    # Check if we're in the right directory
    if not os.path.exists("app.py"):
        print("❌ Error: app.py not found. Please run this script from the project root directory.")
        sys.exit(1)

    # Check if dependencies are installed
    try:
        import flask
        import cv2
        import ultralytics
        import face_recognition
        import speech_recognition
        import mediapipe
        import cvzone
        print("✅ All dependencies verified")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)

    print("🚀 Starting Flask server...")

    # Start the Flask app
    try:
        # Use subprocess to run the Flask app
        process = subprocess.Popen([sys.executable, "app.py"],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE,
                                 text=True)

        # Wait a moment for the server to start
        time.sleep(3)

        # Check if process is still running
        if process.poll() is None:
            print("✅ Flask server started successfully!")
            print("🌐 Opening browser...")
            webbrowser.open("http://localhost:5000")
            print("📱 SenseSync AI is now running at: http://localhost:5000")
            print("\nAvailable modules:")
            print("  • Object Detection & Face Recognition (/blind)")
            print("  • Sign Language Detection (/deaf)")
            print("  • Speech-to-Text (/speech)")
            print("\nPress Ctrl+C to stop the server")

            # Wait for the process to finish
            process.wait()
        else:
            stdout, stderr = process.communicate()
            print("❌ Failed to start Flask server")
            if stderr:
                print(f"Error: {stderr}")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n🛑 Stopping server...")
        process.terminate()
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()