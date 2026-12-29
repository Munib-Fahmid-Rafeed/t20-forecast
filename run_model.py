"""Press Run on this file to train the model and predict the match set in step 7."""
import importlib
import sys
import time

try:
    import lightgbm  # noqa: F401
    import sklearn  # noqa: F401
except ImportError:
    sys.exit("Please install two packages first. In the PyCharm Terminal, type:\n"
             "    .\\.venv\\Scripts\\python.exe -m pip install lightgbm scikit-learn")

STEPS = [("step9_fill_styles", "Working out missing bowling types"),
         ("step6_player_model", "Training and checking the player model"),
         ("step7_predict_match", "Predicting the match")]

if __name__ == "__main__":
    start = time.time()
    for name, label in STEPS:
        print(f"\n##### {label} #####", flush=True)
        importlib.import_module(name).main()
        print(f"  (time so far: {(time.time() - start) / 60:.1f} minutes)")
    print("\nALL DONE.")
    print("To predict another match, change the settings at the top of step7_predict_match.py and run that file.")
