CRICKET T20 PROJECT

How to run
1. In PyCharm: File > Open, and choose this folder.
2. Open the Terminal at the bottom of PyCharm and type:
       python -m pip install numpy pandas
3. Open run_all.py and press Run (the green triangle).
4. When it says ALL DONE, tell Claude to check the results.

What it does
Step 1  downloads the T20 match files from cricsheet.org into "data"
Step 2  turns them into tables in "tables"
Step 3  tests how much recent form should count
Step 4  checks how often teams keep the same XI

If a download fails, the program prints the link. Open it in your browser,
save the zip into "data" without unzipping it, and press Run again.

Match data: Cricsheet (https://cricsheet.org), Open Data Commons Attribution License.

THE PLAYER MODEL
1. In the PyCharm Terminal, once:
       .\.venv\Scripts\python.exe -m pip install lightgbm scikit-learn
2. Run step8_player_styles.py once, to look up bowling types on Wikipedia.
3. Run run_model.py. It trains and checks the model, then predicts one match.
4. For another match, change the settings at the top of step7_predict_match.py
   and run that file. It uses each team's last XI unless you list one.

Bowling types come from Wikipedia (CC BY-SA 4.0) and Wikidata (CC0).

WHO WILL WIN (match simulator)
1. Run run_model.py first, then run_simulator.py once. It uses PyTorch and your GPU.
2. After that, step7_predict_match.py also shows each team's chance of winning.

To bring in new matches: delete the zip files in "data", then run run_all.py,
run_model.py and run_simulator.py again.
