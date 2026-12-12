"""
CardioRisk AI - Multi-Modal Scaled Architecture Evaluation Engine
Delegates directly to the real held-out evaluation and calibration pipeline
in scripts/retrain_and_calibrate_all.py (zero synthetic Beta probabilities).
"""
import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
target_script = os.path.join(PROJECT_ROOT, "scripts", "retrain_and_calibrate_all.py")

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, "-u", target_script] + sys.argv[1:]))
