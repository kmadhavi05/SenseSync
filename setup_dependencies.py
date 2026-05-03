#!/usr/bin/env python3
"""Setup script to install and verify all AI dependencies."""
import subprocess
import sys

def run_command(cmd, description):
    """Run a command and report status."""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
        if result.returncode == 0:
            print(f"✅ {description} - SUCCESS")
            return True
        else:
            print(f"❌ {description} - FAILED")
            return False
    except Exception as e:
        print(f"❌ {description} - ERROR: {e}")
        return False

def main():
    """Install all required packages."""
    packages = [
        ("pip install SpeechRecognition", "Install SpeechRecognition"),
        ("pip install cvzone", "Install cvzone"),
        ("pip install mediapipe", "Install mediapipe"),
        ("pip install face-recognition", "Install face-recognition"),
        ("pip install git+https://github.com/ageitgey/face_recognition_models", "Install face recognition models"),
    ]
    
    results = {
        "SpeechRecognition": check_import("speech_recognition"),
        "cvzone": check_import("cvzone"),
        "mediapipe": check_import("mediapipe"),
        "dlib": check_import("dlib"),
        "face_recognition": check_import("face_recognition"),
    }
    
    print("\n" + "="*60)
    print("  DEPENDENCY CHECK")
    print("="*60)
    for name, available in results.items():
        status = "✅ AVAILABLE" if available else "❌ MISSING"
        print(f" {name:25} {status}")
    
    if not all(results.values()):
        print("\nInstalling missing packages...")
        for cmd, desc in packages:
            run_command(cmd, desc)

def check_import(module_name):
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False

if __name__ == "__main__":
    main()
