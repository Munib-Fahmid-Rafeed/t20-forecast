"""STEP 6: predict each batter's runs and each bowler's wickets and runs conceded.

First it adds one factor at a time and measures how much each helps on the newest
matches, which it has not seen. Then it trains the final models on everything and
saves them in the "models" folder for step 7.
"""
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import step5_ratings
from step1_download import HERE
from step2_build import TABLES
from step3_form_test import RESULTS, deviance

warnings.filterwarnings("ignore", category=UserWarning)
MODELS = HERE / "models"
TEST_FROM = pd.Timestamp("2024-10-12")   # same newest matches as the form test

BAT_STEPS = [
    ("League and batting position", ["league_rate", "league_out", "position_runs", "position"]),
    ("+ his own level", ["bat_rating", "bat_out_rating", "innings_rating", "balls_faced", "bat_evidence",
                         "career_matches", "weight_matches", "bat_chance"]),
    ("+ ground", ["ground_runs", "ground_out"]),
    ("+ opposition bowling", ["attack_rating", "attack_out"]),
    ("+ team-mates, home, rest", ["mates_rating", "mates_out", "home", "rest_days", "league_share"]),
    ("+ recent form", ["form"]),
    ("+ pace and spin match-ups", ["match_up", "match_up_out", "spin_share"]),
    ("+ batting first or second", ["bat_first"]),
]
BOWL_STEPS = [
    ("League and usual overs", ["league_rate", "league_out", "balls_bowled", "bowl_share"]),
    ("+ his own level", ["bowl_rating", "bowl_out_rating", "bowl_evidence", "career_matches", "weight_matches"]),
    ("+ ground", ["ground_runs", "ground_out"]),
    ("+ opposition batting", ["opp_bat_rating", "opp_bat_out"]),
    ("+ team-mates, home, rest", ["mates_rating", "home", "rest_days", "league_share"]),
    ("+ pace and spin match-ups", ["their_match_up", "their_match_up_out"]),
    ("+ left and right-handers", ["their_hand_up", "their_hand_up_out"]),
    ("+ ground for his type", ["is_spin", "ground_helps", "ground_helps_out"]),
    ("+ bowling first or second", ["bat_first"]),
]
# These are measured above but left out of the final batting model, because they did not
# help on earlier matches. Batting hand is not used for batters at all: it is known mostly
# for players who became well known LATER, so it would leak the future.
NOT_USED = {"form", "match_up", "match_up_out", "spin_share"}
BAT_USED = [c for _, cols in BAT_STEPS for c in cols if c not in NOT_USED]
BOWL_USED = [c for _, cols in BOWL_STEPS for c in cols]
TREES = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.7, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=10, verbose=-1, n_estimators=320)


class Amount:
    """Expected runs or wickets: average of boosted trees and a simple regression."""

    def fit(self, d, cols, target):
        self.cols, self.fill = cols, d[cols].median()
        self.trees = lgb.LGBMRegressor(objective="poisson", random_state=0, **TREES).fit(d[cols], d[target])
        self.line = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=1000))
        self.line.fit(np.log1p(d[cols].fillna(self.fill)), d[target])
        return self

    def predict(self, d):
        x = d[self.cols]
        return (self.trees.predict(x) + self.line.predict(np.log1p(x.fillna(self.fill)))) / 2


class Chance:
    """The chance that something happens, such as scoring 30 or more."""

    def fit(self, d, cols, event):
        self.cols = cols
        self.trees = lgb.LGBMClassifier(random_state=0, **dict(TREES, n_estimators=200)).fit(d[cols], event)
        return self

    def predict(self, d):
        return self.trees.predict_proba(d[self.cols])[:, 1]


def with_bat_first(f):
    first = f[f["innings"] == 1].groupby("match_id")["team"].first()
    known = f["match_id"].map(first)
    return f.assign(bat_first=(f["team"] == known).astype(float).where(known.notna()))


def train(bat, bowl, everyone):
    return dict(
        runs=Amount().fit(bat, BAT_USED, "runs"),
        run30=Chance().fit(bat, BAT_USED, bat["runs"] >= 30),
        run50=Chance().fit(bat, BAT_USED, bat["runs"] >= 50),
        bats=Chance().fit(everyone, BAT_USED, everyone["batted"]),
        wickets=Amount().fit(bowl, BOWL_USED, "wickets"),
        wkt2=Chance().fit(bowl, BOWL_USED, bowl["wickets"] >= 2),
        conceded=Amount().fit(bowl, BOWL_USED, "conceded"),
        overs=Amount().fit(bowl, BOWL_USED, "bowled_balls"),
        bowls=Chance().fit(everyone, BOWL_USED, everyone["bowled"]),
    )


def explained(y, p):
    return 100 * (1 - deviance(y, p).mean() / deviance(y, np.full(len(y), y.mean())).mean())


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    print("  rating every player (about a minute) ...", flush=True)
    f = step5_ratings.build_features()
    f = with_bat_first(f[f["date"] >= "2008-01-01"].reset_index(drop=True))
    f = f[f["bat_first"].notna()]
    bat, bowl = f[f["batted"]], f[f["bowled"]]
    old, new = (lambda d: d[d["date"] < TEST_FROM]), (lambda d: d[d["date"] >= TEST_FROM])
    say("PLAYER MODEL")
    say(f"Trained on matches before {TEST_FROM:%d %b %Y}. Checked on {new(f)['match_id'].nunique():,} matches after that, "
        f"up to {f['date'].max():%d %b %Y}.")
    say("\nHow much of the difference between performances each step explains, in % (higher is better)")
    for title, d, target, steps in (("BATTING: runs", bat, "runs", BAT_STEPS),
                                    ("BOWLING: wickets", bowl, "wickets", BOWL_STEPS),
                                    ("BOWLING: runs conceded", bowl, "conceded", BOWL_STEPS)):
        a, b = old(d), new(d)
        club = (b["league"] != "t20i").values
        say(f"\n  {title:<30}{'All T20s':>10}{'Leagues':>10}{'National':>10}")
        cols = []
        for name, extra in steps:
            cols = cols + extra
            p, y = Amount().fit(a, cols, target).predict(b), b[target].values
            say(f"  {name:<30}{explained(y, p):>10.1f}{explained(y[club], p[club]):>10.1f}"
                f"{explained(y[~club], p[~club]):>10.1f}")

    m = train(old(bat), old(bowl), old(f))
    b, w, e = new(bat).copy(), new(bowl).copy(), new(f)
    b["p"], b["p30"], b["p50"] = m["runs"].predict(b), m["run30"].predict(b), m["run50"].predict(b)
    w["p"], w["p2"] = m["wickets"].predict(w), m["wkt2"].predict(w)

    say("\nCan the chances be trusted? (each group is a fifth of the players)")
    for title, d, p, hit in (("30+ runs", b, "p30", b["runs"] >= 30), ("50+ runs", b, "p50", b["runs"] >= 50),
                             ("2+ wickets", w, "p2", w["wickets"] >= 2)):
        q = pd.qcut(d[p], 5, labels=False)
        g = pd.DataFrame({"said": d[p], "was": hit.astype(float)}).groupby(q).mean() * 100
        say(f"  {title:<12} we said: " + "".join(f"{v:>6.0f}%" for v in g["said"]))
        say(f"  {'':<12} it was : " + "".join(f"{v:>6.0f}%" for v in g["was"]))

    # career average = plain runs per innings, before the match
    whole = bat.sort_values(["date", "match_id"])
    before = whole.groupby("player_id")["runs"].cumsum() - whole["runs"]
    count = whole.groupby("player_id").cumcount()
    b["plain"] = (before / count.where(count > 0)).reindex(b.index).fillna(whole["runs"].mean())
    typical = old(bat)["runs"].mean()
    say("\nTypical miss, in runs, for one innings (root mean square, lower is better)")
    for name, p in (("Same guess for everyone", np.full(len(b), typical)), ("Career average", b["plain"]), ("Our model", b["p"])):
        say(f"  {name:<28}{np.sqrt(((b['runs'] - p) ** 2).mean()):>8.1f}")

    side = b.groupby(["match_id", "team"])
    sides = b[side["runs"].transform("size") >= 5]
    groups = sides.groupby(["match_id", "team"])
    top = sides["runs"] == groups["runs"].transform("max")
    say("\nPicking each team's top scorer")
    say(f"  {'Random pick':<28}{100 * (top.groupby([sides['match_id'], sides['team']]).mean()).mean():>8.0f}%")
    for name, col in (("Highest career average", "plain"), ("Our model", "p")):
        say(f"  {name:<28}{100 * top.loc[groups[col].idxmax()].mean():>8.0f}%")

    print("\n  training the final models on all matches ...", flush=True)
    joblib.dump(train(bat, bowl, f), MODELS / "player_models.joblib")
    (RESULTS / "player_model.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to {RESULTS / 'player_model.txt'}")


if __name__ == "__main__":
    # models are saved under this file's name, so step 7 can open them
    import step6_player_model
    step6_player_model.main()
