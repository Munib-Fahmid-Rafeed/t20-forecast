"""STEP 9: work out the missing bowling types from the match data.

Spinners bowl more in the middle overs, get stumpings and bowl fewer wides and
no-balls. A model learns this from bowlers whose type we know, and gives every other
bowler a chance of being a spinner. Known types are never changed.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from step2_build import TABLES
from step3_form_test import RESULTS


def main():
    RESULTS.mkdir(exist_ok=True)
    styles = pd.read_csv(TABLES / "styles.csv", keep_default_na=False).drop_duplicates("player_id").set_index("player_id")
    b = pd.read_csv(TABLES / "balls.csv.gz", keep_default_na=False, dtype={"wicket": str},
                    usecols=["match_id", "over", "bowler_id", "batter_runs", "wides", "noballs", "byes", "legbyes", "wicket"])
    b["over"] = b["over"].clip(upper=19)
    k = b["bowler_id"]
    g = b.groupby(k)
    x = pd.DataFrame({"balls": g.size()})
    for name, lo, hi in (("first2", 0, 1), ("rest_powerplay", 2, 5), ("overs7_10", 6, 9), ("overs11_15", 10, 14),
                         ("overs16_18", 15, 17), ("last2", 18, 19)):
        x[name] = b["over"].between(lo, hi).groupby(k).mean()
    prior = 60.0
    for name, flag in (("wides", b["wides"] > 0), ("noballs", b["noballs"] > 0), ("byes", b["byes"] > 0),
                       ("legbyes", b["legbyes"] > 0), ("sixes", b["batter_runs"] == 6), ("fours", b["batter_runs"] == 4),
                       ("singles", b["batter_runs"] == 1), ("dots", b["batter_runs"] == 0),
                       ("stumped", b["wicket"] == "stumped"), ("bowled", b["wicket"] == "bowled"), ("lbw", b["wicket"] == "lbw")):
        x[name] = (flag.groupby(k).sum() + prior * flag.mean()) / (x["balls"] + prior)
    known = styles["bowling"].reindex(x.index).fillna("")
    train = (known != "") & (x["balls"] >= 60)
    y = (known[train] == "spin").astype(int)
    model = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1)
    held_out = cross_val_predict(model, x[train], y, cv=10, method="predict_proba")[:, 1]
    model.fit(x[train], y)
    p = pd.Series(model.predict_proba(x)[:, 1], index=x.index)
    p = p.where(x["balls"] >= 30, 0.4 + (p - 0.4) * x["balls"] / 30)
    p[known == "spin"], p[known == "pace"] = 1.0, 0.0

    out = pd.DataFrame({"spin_chance": p.round(3), "known": known != "", "detail": styles["bowling_detail"].reindex(x.index).fillna("")})
    out = out.join(styles[["batting_hand"]], how="outer")
    out["spin_chance"] = out["spin_chance"].fillna(0.4)
    out["known"] = out["known"].fillna(False).astype(bool)
    out = out.fillna("")
    out.index.name = "player_id"
    out.to_csv(TABLES / "bowling_types.csv")
    right = (held_out > 0.5) == y
    sure = np.abs(held_out - 0.5) > 0.35
    todo = (known == "") & (x["balls"] >= 60)
    clear = todo & ((p - 0.5).abs() > 0.35)
    share = lambda m: x.loc[m, "balls"].sum() / x["balls"].sum()
    text = "\n".join([
        "MISSING BOWLING TYPES", f"Tested on {train.sum():,} bowlers whose type we know, each hidden in turn:",
        f"  right for {right.mean():.0%} of them, and for {right[sure].mean():.0%} when the model was sure ({sure.mean():.0%} of cases)",
        f"  separation score {roc_auc_score(y, held_out):.3f} (1.0 is perfect, 0.5 is guessing)",
        f"Known from Wikipedia: {share(known != ''):.0%} of all balls. Now also worked out with confidence: {share(clear):.0%}.",
        f"Still unsure: {share((known == '') & ~clear):.0%}. These count partly as pace and partly as spin."])
    (RESULTS / "bowling_types.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
