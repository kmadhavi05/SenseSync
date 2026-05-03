"""Start Flask server and run basic diagnostics."""
import subprocess
import time
import sys

print("\n" + "="*70)
print("STARTING FLASK SERVER")
print("="*70 + "\n")

# Start Flask in the background
flask_proc = subprocess.Popen(
    [sys.executable, "app.py"],
    cwd=r"C:\Users\raju\Downloads\hacakathon-main\hacakathon-main",
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

# Wait for server to start
print("Waiting for Flask to start (5 seconds)...")
time.sleep(5)

print("\n" + "-"*70)
print("Flask server should now be running on http://localhost:5000")
print("-"*70)
print("\nYou can now:")
print("1. Go to http://localhost:5000/speech for Sign Language Detection")
print("2. Go to http://localhost:5000/blind for Object & Face Detection")
print("3. Go to http://localhost:5000/deaf for Speech-to-Text")
print("\nPress Ctrl+C to stop the server")
print("-"*70 + "\n")

# Keep the process alive
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\n\nShutting down Flask server...")
    flask_proc.terminate()
    flask_proc.wait()
    print("Flask server stopped.")
