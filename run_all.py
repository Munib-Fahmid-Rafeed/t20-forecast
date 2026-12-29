"""Press Run on this file. It does everything, step by step."""
import sys
import time
import traceback

try:
    import numpy  # noqa: F401
    import pandas  # noqa: F401
except ImportError:
    sys.exit("Please install the two packages first. In the PyCharm Terminal, type:\n"
             "    python -m pip install numpy pandas")

import step1_download
import step2_build
import step3_form_test
import step4_lineup_check

STEPS = [
    ("STEP 1 of 4: downloading data", step1_download.main),
    ("STEP 2 of 4: building tables", step2_build.main),
    ("STEP 3 of 4: recent form test", step3_form_test.main),
    ("STEP 4 of 4: line-up check", step4_lineup_check.main),
]


def main():
    start = time.time()
    step3_form_test.RESULTS.mkdir(exist_ok=True)
    error_file = step3_form_test.RESULTS / "error.txt"
    if error_file.exists():
        error_file.unlink()
    for name, step in STEPS:
        print(f"\n##### {name} #####", flush=True)
        try:
            step()
        except (Exception, SystemExit) as error:
            error_file.write_text(f"{name}\n{traceback.format_exc()}", encoding="utf-8")
            print(f"\nStopped: {error}")
            print("The details are saved in results/error.txt. Tell Claude to look at it.")
            return
        print(f"  (time so far: {(time.time() - start) / 60:.1f} minutes)")
    print("\nALL DONE. The results are in the 'results' folder. Tell Claude to check them.")


if __name__ == "__main__":
    main()
