"""STEP 4: how good is the simplest line-up guess, "same XI as last match"?

This is the number our own line-up model will have to beat.
"""
import pandas as pd

from step1_download import LEAGUES
from step2_build import TABLES
from step3_form_test import RESULTS


def main():
    RESULTS.mkdir(exist_ok=True)
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    d = pd.read_csv(TABLES / "lineups.csv", parse_dates=["date"], dtype={"match_id": str, "player_id": str})
    sides = d.groupby(["league", "team", "date", "match_id"])["player_id"].agg(set).reset_index()
    sides = sides.sort_values(["league", "team", "date", "match_id"])
    prev = sides.groupby(["league", "team"])
    sides["last"], sides["last_date"] = prev["player_id"].shift(), prev["date"].shift()
    sides = sides.dropna(subset=["last"])
    sides["size"] = sides["player_id"].map(len)
    sides = sides[sides["size"].between(11, 13) & sides["last"].map(len).between(11, 13)].copy()
    sides["same"] = [len(a & b) / len(a) * 11 for a, b in zip(sides["player_id"], sides["last"])]
    sides["gap"] = (sides["date"] - sides["last_date"]).dt.days
    say("LINE-UP CHECK: how many of the 11 also played the team's previous match?")
    say("(Teams listed with 12 or 13 names, for example with an Impact Player, are scaled to 11.)\n")
    say(f"  {'Competition':<34}{'Within 30 days':>16}{'Longer gap':>13}{'Unchanged XI':>15}{'Sides':>9}")
    for league, (_, label) in LEAGUES.items():
        s = sides[sides["league"] == league]
        if s.empty:
            continue
        near, far = s[s["gap"] <= 30], s[s["gap"] > 30]
        say(f"  {label:<34}{near['same'].mean():>16.1f}{far['same'].mean():>13.1f}"
            f"{(near['same'] > 10.99).mean():>15.0%}{len(s):>9,}")
    (RESULTS / "lineup_check.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {RESULTS / 'lineup_check.txt'}")


if __name__ == "__main__":
    main()
