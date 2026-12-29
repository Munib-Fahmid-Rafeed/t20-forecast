"""STEP 7: predict one match. Change the settings below, then press Run.

Run run_model.py once before this, so that the player models exist. If
run_simulator.py has been run too, it also gives each team's chance of winning.
"""
import joblib
import pandas as pd

import step5_ratings
from step1_download import LEAGUES
from step3_form_test import RESULTS
from step6_player_model import MODELS

# ------------------------------------------------------------------ settings
LEAGUE = "bbl"                    # t20i, ipl, psl, bpl, bbl, ntb or sma
TEAM_A = "Sydney Thunder"
TEAM_B = "Melbourne Renegades"
GROUND = ""                       # part of the name is enough; empty = Team A's usual ground
DATE = ""                         # like 2026-12-30; empty = the day after the last match we have
# Playing XIs. Leave empty to use each team's last XI. Otherwise list names as Cricsheet
# writes them, for example ["SR Watson", "UT Khawaja"].
XI_A = []
XI_B = []
SIMULATIONS = 10000               # how many times the match is played
# ---------------------------------------------------------------------------


def find(wanted, options, what):
    options = sorted(set(options))
    exact = [o for o in options if o.lower() == wanted.lower()]
    close = exact or [o for o in options if wanted.lower() in o.lower()]
    if len(close) == 1:
        return close[0]
    shown = ", ".join(close or options)
    raise SystemExit(f"{'More than one' if close else 'No'} {what} matches '{wanted}'. Choose from: {shown}")


def play(f, teams):
    """Play the match many times and describe who wins and with what scores."""
    if not (MODELS / "ball_model.pt").exists():
        return ["", "(Run run_simulator.py once to add each team's chance of winning.)"]
    import numpy as np
    import step11_simulate as sim
    print(f"  playing the match {SIMULATIONS:,} times ...", flush=True)
    ids, sides, data = sim.line_up(f)
    if not ids:
        return ["", "(No win chance: each team needs at least 11 players.)"]
    r = sim.simulate(sim.load_model(), data, SIMULATIONS)
    order, who = sides[0]
    win = r["win"][0].cpu().numpy()
    total, first = r["totals"][0].cpu().numpy(), r["first"][0].cpu().numpy()
    runs, wkts = r["runs"][0].cpu().numpy(), r["wickets"][0].cpu().numpy()
    names = dict(zip(f["player_id"], f["player"]))
    out = ["", f"WHO WILL WIN?  (match played {SIMULATIONS:,} times, toss unknown)"]
    for t in teams:
        k = order.index(t)
        chance = win.mean() if k == 0 else 1 - win.mean()
        lo, mid, hi = np.percentile(total[first == k, k], [10, 50, 90])
        out.append(f"  {t:<30}{chance:>5.0%}   batting first: about {mid:.0f} (usually {lo:.0f} to {hi:.0f})")
    for title, stat in (("Most likely top scorers", runs), ("Most likely best bowlers", wkts)):
        out.append(f"  {title}:")
        for t in teams:
            k = order.index(t)
            x = stat[:, k, :len(who[k])] + np.random.default_rng(0).random((len(stat), len(who[k]))) * 0.01
            top = np.bincount(x.argmax(1), minlength=len(who[k])) / len(x)
            best = np.argsort(-top)[:3]
            out.append(f"    {t:<28}" + ", ".join(f"{names[who[k][b]]} {top[b]:.0%}" for b in best))
    return out


def main():
    path = MODELS / "player_models.joblib"
    if not path.exists():
        raise SystemExit("Please run step6_player_model.py first.")
    if LEAGUE not in LEAGUES:
        raise SystemExit(f"LEAGUE must be one of: {', '.join(LEAGUES)}")
    models = joblib.load(path)
    matches, bat, bowl, names, balls = step5_ratings.load_tables()
    here = matches[matches["league"] == LEAGUE]
    options = list(here["team1"]) + list(here["team2"])
    teams = [find(t, options, "team") for t in (TEAM_A, TEAM_B)]
    if teams[0] == teams[1]:
        raise SystemExit("TEAM_A and TEAM_B are the same team.")
    if GROUND:
        ground = find(GROUND, here["venue"], "ground")
    else:
        played = here[(here["team1"] == teams[0]) | (here["team2"] == teams[0])].sort_values("date")
        if LEAGUE == "t20i":     # at home a country meets many different opponents, on tour only one
            played = played[played["date"] >= played["date"].max() - pd.Timedelta(days=3650)]
            rival = played["team1"].where(played["team1"] != teams[0], played["team2"])
            ground = rival.groupby(played["venue"]).nunique().sort_values().index[-1]
        else:
            ground = played.tail(30)["venue"].mode().iloc[0]
    date = pd.Timestamp(DATE) if DATE else matches["date"].max() + pd.Timedelta(days=1)

    rows, notes = [], []
    when = matches.set_index("match_id")["date"]
    league_names = names[names["league"] == LEAGUE]
    for team, xi in zip(teams, (XI_A, XI_B)):
        past = league_names[league_names["team"] == team]
        past = past.assign(when=past["match_id"].map(when))
        past = past[past["when"] < date]
        if xi:
            for name in xi:
                known = names[names["player"].str.lower() == name.lower()]
                if known.empty:
                    raise SystemExit(f"Player not found: {name}. Use the name as Cricsheet writes it.")
                own = known[known["team"] == team]
                rows.append((team, (own if len(own) else known)["player_id"].iloc[-1], known["player"].iloc[-1]))
            notes.append(f"{team}: the XI you typed in")
        else:
            if past.empty:
                raise SystemExit(f"No earlier match found for {team}.")
            last = past.sort_values(["when", "match_id"])["match_id"].iloc[-1]
            rows += [(team, r.player_id, r.player) for r in past[past["match_id"] == last].itertuples()]
            notes.append(f"{team}: line-up NOT confirmed, using the team from {when[last]:%d %b %Y}")

    # add the coming match to the tables, so it is rated exactly like the past ones
    coming = {c: "" for c in matches.columns}
    coming.update(match_id="NEXT", league=LEAGUE, date=date, venue=ground, team1=teams[0], team2=teams[1])
    keep = matches["date"] < date
    tables = (pd.concat([matches[keep], pd.DataFrame([coming])], ignore_index=True), bat, bowl,
              pd.concat([names, pd.DataFrame([dict(match_id="NEXT", league=LEAGUE, date=str(date.date()), team=t,
                                                  player_id=i, player=n) for t, i, n in rows])], ignore_index=True), balls)
    print("  rating every player up to today ...", flush=True)
    f = step5_ratings.build_features(tables)
    if (MODELS / "ball_model.pt").exists():
        from step11_simulate import add_overs_profile
        whole = pd.read_csv(step5_ratings.TABLES / "balls.csv.gz", usecols=["match_id", "bowler_id", "innings", "over"],
                            dtype={"match_id": str, "bowler_id": str})
        f = add_overs_profile(f, whole)
    f = f[f["match_id"] == "NEXT"].copy()
    # the toss is unknown, so average "bats first" and "bats second"
    ways = [f.assign(bat_first=v) for v in (1.0, 0.0)]
    for name, model in models.items():
        f[name] = sum(model.predict(d) for d in ways) / 2

    guess = "" if GROUND else " (ground guessed)"
    lines = [f"{teams[0]} v {teams[1]}", f"{LEAGUES[LEAGUE][1]}, {ground}{guess}, {date:%d %b %Y}"] + notes
    lines += play(f, teams)
    types = step5_ratings.load_types()

    def strength(r):
        """Only said when his record shows a clear difference after allowing for small samples."""
        if r.bat_evidence < 300:   # too few balls faced to say
            return ""
        gap = r.vs_spin / r.vs_pace
        return "  better v spin" if gap > 1.08 else "  better v pace" if gap < 0.93 else ""

    def bowling_kind(p):
        spin, detail, _ = types.get(p, (0.4, "", ""))
        return detail or ("spin (worked out)" if spin > 0.85 else "pace (worked out)" if spin < 0.15 else "type unknown")

    for team in teams:
        t = f[f["team"] == team]
        lines += ["", team.upper(), f"  {'BATTING':<24}{'If he bats':>12}{'30+':>7}{'50+':>7}{'Chance of batting':>20}"]
        for r in t.sort_values("position", na_position="last").itertuples():
            new = "  (new: limited data)" if r.career_matches < 5 else ""
            lines.append(f"  {r.player:<24}{r.runs:>7.0f} runs{r.run30:>7.0%}{r.run50:>7.0%}{r.bats:>20.0%}{strength(r)}{new}")
        lines.append(f"  {'BOWLING':<24}{'Wickets':>12}{'2+':>7}{'Runs off a full 4 overs':>26}")
        for r in t[t["bowls"] >= 0.4].sort_values("wickets", ascending=False).itertuples():
            lines.append(f"  {r.player:<24}{r.wickets:>12.1f}{r.wkt2:>7.0%}{24 * r.conceded / max(r.overs, 6):>26.0f}  {bowling_kind(r.player_id)}")
    lines += ["", "These are averages. One innings can easily be far above or below them."]
    text = "\n".join(lines)
    print("\n" + text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "next_match.txt").write_text(text, encoding="utf-8")
    print(f"\nSaved to {RESULTS / 'next_match.txt'}")


if __name__ == "__main__":
    main()
