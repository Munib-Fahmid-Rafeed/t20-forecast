"""STEP 12: replay the newest matches and check the simulator honestly.

It uses the ball model that was trained only on older matches, ratings from before each
match, the real playing XIs, and does NOT know who won the toss.
"""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import step5_ratings
import step11_simulate as sim
from step10_ball_model import DEVICE
from step2_build import TABLES
from step3_form_test import RESULTS
from step6_player_model import TEST_FROM

SIMS = 400


def simple_table(f, matches):
    """One row per match for a plain formula: difference in team ratings and home ground."""
    log = lambda c: np.log(f[c])
    g = pd.DataFrame({"match_id": f["match_id"], "team": f["team"],
                      "bowl": log("attack_rating"), "bowl_out": log("attack_out"),
                      "bat": log("opp_bat_rating"), "bat_out": log("opp_bat_out"), "home": f["home"]})
    g = g.groupby(["match_id", "team"], sort=False).mean().reset_index()
    a, b = g.groupby("match_id").nth(0).set_index("match_id"), g.groupby("match_id").nth(1).set_index("match_id")
    d = a.drop(columns="team") - b.drop(columns="team")
    d["team_a"], d["team_b"] = a["team"], b["team"]
    info = matches.set_index("match_id")
    d["winner"], d["league"], d["date"] = info["winner"], info["league"], info["date"]
    d = d.dropna()
    return d[(d["winner"] == d["team_a"]) | (d["winner"] == d["team_b"])].assign(y=lambda x: (x["winner"] == x["team_a"]) * 1)


def last_ten(matches):
    """Share of the last ten matches each team won, before each match."""
    rows, past = {}, {}
    for r in matches.sort_values(["date", "match_id"]).itertuples():
        rows[r.match_id] = {t: np.mean(past.get(t, [0.5])[-10:]) for t in (r.team1, r.team2)}
        if r.winner:
            for t in (r.team1, r.team2):
                past.setdefault(t, []).append(float(t == r.winner))
    return rows


def main():
    start = time.time()
    RESULTS.mkdir(exist_ok=True)
    print("  rating every player ...", flush=True)
    tables = step5_ratings.load_tables()
    matches = tables[0]
    f = step5_ratings.build_features(tables)
    balls = pd.read_csv(TABLES / "balls.csv.gz", usecols=["match_id", "bowler_id", "innings", "over"], dtype={"match_id": str})
    f = sim.add_overs_profile(f, balls)
    new = f[f["date"] >= TEST_FROM]
    model = sim.load_model("ball_model_test.pt")
    ids, sides, data = sim.line_up(new)
    print(f"  playing {len(ids):,} matches {SIMS} times each on the {'GPU' if DEVICE == 'cuda' else 'processor'} ...", flush=True)
    wins, runs, batted = [], [], []
    for k in range(0, len(ids), 100):
        r = sim.simulate(model, {n: v[k:k + 100] for n, v in data.items()}, SIMS, seed=k)
        wins.append(r["win"].mean(1).cpu().numpy())
        runs.append((r["runs"].sum(1) / r["batted"].sum(1).clamp(min=1)).cpu().numpy())
        batted.append(r["batted"].mean(1).cpu().numpy())
        if k % 500 == 0:
            print(f"    {min(k + 100, len(ids)):,} of {len(ids):,}  ({(time.time() - start) / 60:.1f} minutes)", flush=True)
    wins, runs = np.concatenate(wins), np.concatenate(runs)
    by_id = {m: (s[0], p) for m, s, p in zip(ids, sides, wins)}

    d = simple_table(f, matches)
    d = d[d["date"] >= "2008-01-01"]
    cols = ["bowl", "bowl_out", "bat", "bat_out", "home"]
    old, t = d[d["date"] < TEST_FROM], d[(d["date"] >= TEST_FROM) & d.index.isin(by_id)].copy()
    line = LogisticRegression(C=10).fit(np.vstack([old[cols], -old[cols]]), np.r_[old["y"], 1 - old["y"]])
    t["formula"] = line.predict_proba(t[cols].values)[:, 1]
    t["sim"] = [by_id[m][1] if by_id[m][0][0] == a else 1 - by_id[m][1] for m, a in zip(t.index, t["team_a"])]
    ten = last_ten(matches)
    t["ten"] = [0.5 + (ten[m].get(a, .5) - ten[m].get(b, .5)) / 2 for m, a, b in zip(t.index, t["team_a"], t["team_b"])]
    t["both"] = (t["sim"] + t["formula"]) / 2

    lines = ["WHO WILL WIN?", f"{len(t):,} matches from {TEST_FROM:%d %b %Y} to {t['date'].max():%d %b %Y}, toss unknown.", "",
             f"  {'Winners picked correctly':<30}{'All':>8}{'Leagues':>10}{'National':>10}"]
    parts = [np.ones(len(t), bool), (t["league"] != "t20i").values, (t["league"] == "t20i").values]
    right = lambda p, m: ((p[m] > .5) == (t["y"].values[m] == 1)).mean() * (1 - (p[m] == .5).mean()) + .5 * (p[m] == .5).mean()
    names = (("Better record, last 10 games", "ten"), ("Simple rating formula", "formula"), ("Simulator", "sim"), ("Simulator + formula", "both"))
    for n, c in names:
        lines.append(f"  {n:<30}" + "".join(f"{right(t[c].values, m):>{w}.1%}" for m, w in zip(parts, (8, 10, 10))))
    lines += ["", f"  {'Error of the chances (lower is better; a coin toss is 0.693)'}"]
    miss = lambda p, m: -np.log(np.clip(np.where(t["y"].values[m] == 1, p[m], 1 - p[m]), .01, 1)).mean()
    for n, c in names[1:]:
        lines.append(f"  {n:<30}" + "".join(f"{miss(t[c].values, m):>{w}.3f}" for m, w in zip(parts, (8, 10, 10))))
    lines += ["", "  By competition (simulator + formula)"]
    for lg, g in t.groupby("league"):
        lines.append(f"    {lg:<6}{((g['both'] > .5) == (g['y'] == 1)).mean():>6.0%} of {len(g):,}")
    lines += ["", "  Can the chances be trusted?  (favourite's chance: how often the favourite won)"]
    fav, won = np.maximum(t["both"], 1 - t["both"]), (t["both"] > .5) == (t["y"] == 1)
    for lo, hi in ((.5, .55), (.55, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
        k = (fav >= lo) & (fav < hi)
        if k.sum() >= 20:
            lines.append(f"    we said {fav[k].mean():.0%}: it was {won[k].mean():.0%}   ({k.sum()} matches)")

    # player runs from the same simulations
    look = {(m, p): runs[i, s, j] for i, (m, sd) in enumerate(zip(ids, sides)) for s in (0, 1) for j, p in enumerate(sd[1][s])}
    b = new[new["batted"]]
    x = np.array([look.get(k, np.nan) for k in zip(b["match_id"], b["player_id"])])
    ok = ~np.isnan(x)
    y = b["runs"].values.astype(float)
    lines += ["", f"  Batters' runs from the simulator: typical miss {np.sqrt(((y - x)[ok] ** 2).mean()):.1f} runs "
                  f"(player model: 18.3); average {x[ok].mean():.1f}, really {y[ok].mean():.1f}"]
    text = "\n".join(lines)
    print("\n" + text)
    (RESULTS / "winner_check.txt").write_text(text, encoding="utf-8")
    t.to_csv(RESULTS / "winner_check.csv")
    print(f"\n  done in {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
