"""Press Run on this file to train the ball model, check it, and predict a match.

Run run_model.py first. PyTorch is needed; it uses your GPU if it can.
"""
import importlib
import sys
import time

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed. In the PyCharm Terminal, type:\n"
             "    .\\.venv\\Scripts\\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128")

STEPS = [("step10_ball_model", "Training the ball-by-ball model"),
         ("step12_check_winners", "Replaying recent matches to check the winners"),
         ("step7_predict_match", "Predicting the match")]

if __name__ == "__main__":
    start = time.time()
    print("GPU found: " + torch.cuda.get_device_name(0) if torch.cuda.is_available()
          else "No GPU found, so this will use the processor and be slower.")
    for name, label in STEPS:
        print(f"\n##### {label} #####", flush=True)
        importlib.import_module(name).main()
        print(f"  (time so far: {(time.time() - start) / 60:.1f} minutes)", flush=True)
    print("\nALL DONE. Tell Claude to check the results.")
