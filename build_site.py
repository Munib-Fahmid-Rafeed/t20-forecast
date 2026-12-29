"""Builds the website: predicts upcoming matches, records results, writes the pages.

RULE THAT KEEPS THE SCORECARD HONEST: a prediction is locked before the match day has
begun anywhere in the world. A match that has no prediction by then never gets one.
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil

import joblib
import numpy as np
import pandas as pd

import lineups
import site_fixtures
import step5_ratings
import step11_simulate as sim
from step1_download import HERE, LEAGUES
from step2_build import RENAMED
from step6_player_model import MODELS

DOCS = HERE / "docs"
RECORD = HERE / "site" / "predictions.json"
DAYS_AHEAD = 7
SIMULATIONS = 10000
NOW = dt.datetime.now(dt.timezone.utc)


def locked(match, now):
    """True from 11:00 UTC on the day before the match, when its date begins in the far east."""
    start = dt.datetime.fromisoformat(match["date"]).replace(tzinfo=dt.timezone.utc)
    return now >= start - dt.timedelta(hours=13)


def ground_name(m, matches):
    """The name Cricsheet uses for this ground."""
    simple = lambda s: re.sub(r"[^a-z]", "", s.lower().replace("international", "").replace("cricket", ""))
    known = matches[["venue", "city", "league"]]
    alias = site_fixtures.GROUNDS.get(m["ground"].lower())
    if alias and (known["venue"] == alias).any():
        return alias
    names = known["venue"].value_counts()
    same = [v for v in names.index if simple(v) == simple(m["ground"])]
    if same:
        return same[0]
    if len(simple(m["ground"])) > 5:
        part = [v for v in names.index if simple(m["ground"]) in simple(v) or (len(simple(v)) > 7 and simple(v) in simple(m["ground"]))]
        if part:
            return part[0]
    town = known[(known["city"].str.lower() == m["city"].lower()) & (known["league"] == m["league"])]["venue"].unique()
    return town[0] if m["city"] and len(town) == 1 else m["ground"]


def team_name(name, league, matches):
    """Cricsheet's name for a team: 'Derbyshire Falcons' on Wikipedia is 'Derbyshire' there."""
    name = RENAMED.get(name, name)
    here = matches[matches["league"] == league]
    recent = here[here["date"] >= here["date"].max() - pd.Timedelta(days=1100)]
    known = sorted(set(recent["team1"]) | set(recent["team2"]))
    if name in known:
        return name
    special = {"Birmingham Bears": "Warwickshire", "Warwickshire": "Birmingham Bears"}.get(name)
    if special in known:
        return special
    close = [k for k in known if name.lower().startswith(k.lower()) or k.lower().startswith(name.lower())]
    return close[0] if len(close) == 1 else name


def predict(coming):
    """Win chances and player forecasts for a list of matches."""
    matches, bat, bowl, names, balls = step5_ratings.load_tables()
    selector = lineups.Selector(names, matches)
    for problem in selector.problems:
        print("  line-ups:", problem)
    label = names.drop_duplicates("player_id", keep="last").set_index("player_id")["player"].to_dict()
    recent = bowl[bowl["match_id"].isin(matches[matches["date"] >= matches["date"].max() - pd.Timedelta(days=900)]["match_id"])]
    named = names[names["match_id"].isin(set(recent["match_id"]))].groupby("player_id").size()
    bowls = (recent.groupby("player_id")["balls"].sum() / named).fillna(0).to_dict()
    rows, extra, info = [], [], {}
    for k, m in enumerate(coming):
        mid, date = f"NEXT{k}", pd.Timestamp(m["date"])
        teams, squad, dates = [team_name(t, m["league"], matches) for t in (m["team1"], m["team2"])], [], []
        chance = {}
        for t in teams:
            guess = selector.likely(m["league"], t, date, bowls)
            if guess is None:
                break
            odds, xi, last = guess
            chance.update({(t, i): c for i, c in odds.items()})
            squad += [(t, i, label.get(i, i.removeprefix("new:"))) for i in xi]
            dates.append(last)
        if len(dates) < 2:
            print(f"  skipped, no past line-up: {m['team1']} v {m['team2']}")
            continue
        row = {c: "" for c in matches.columns}
        row.update(match_id=mid, league=m["league"], date=date, venue=ground_name(m, matches), team1=teams[0], team2=teams[1])
        rows.append(row)
        extra += [dict(match_id=mid, league=m["league"], date=m["date"], team=t, player_id=i, player=n) for t, i, n in squad]
        info[mid] = (m, teams, dates, row["venue"], chance)
    if not rows:
        return {}
    tables = (pd.concat([matches, pd.DataFrame(rows)], ignore_index=True), bat, bowl,
              pd.concat([names, pd.DataFrame(extra)], ignore_index=True), balls)
    f = step5_ratings.build_features(tables)
    whole = pd.read_csv(step5_ratings.TABLES / "balls.csv.gz", usecols=["match_id", "bowler_id", "innings", "over"],
                        dtype={"match_id": str, "bowler_id": str})
    f = sim.add_overs_profile(f, whole)
    f = f[f["match_id"].isin(info)].copy()
    ways = [f.assign(bat_first=v) for v in (1.0, 0.0)]
    for name, model in joblib.load(MODELS / "player_models.joblib").items():
        f["p_" + name] = sum(model.predict(d) for d in ways) / 2
    ids, sides, data = sim.line_up(f)
    net = sim.load_model()
    types = step5_ratings.load_types()
    out = {}
    for k, mid in enumerate(ids):
        m, teams, dates, venue, chance = info[mid]
        r = sim.simulate(net, {n: v[k:k + 1] for n, v in data.items()}, SIMULATIONS, seed=1)
        order, who = sides[k]
        flip = order.index(teams[0])
        win = float(r["win"].mean())
        total, first = r["totals"][0].cpu().numpy(), r["first"][0].cpu().numpy()
        runs, wkts = r["runs"][0].cpu().numpy(), r["wickets"][0].cpu().numpy()
        me = f[f["match_id"] == mid].set_index("player_id")
        entry = dict(m, ground_used=venue, win1=round(win if flip == 0 else 1 - win, 3), teams=[])
        for t, seen in zip(teams, dates):
            s = order.index(t)
            n = len(who[s])
            jitter = np.random.default_rng(0).random((len(runs), n)) * 0.01
            top = lambda x: np.bincount((x[:, s, :n] + jitter).argmax(1), minlength=n) / len(x)
            best_bat, best_bowl = dict(zip(who[s], top(runs))), dict(zip(who[s], top(wkts)))
            lo, mid_, hi = np.percentile(total[first == s, s], [10, 50, 90])
            p = me[me["team"] == t].sort_values("position", na_position="last")
            kind = lambda i: types.get(i, (.4, "", ""))[1] or ("spin" if types.get(i, (.4,))[0] > .85 else "pace" if types.get(i, (.4,))[0] < .15 else "")
            entry["teams"].append(dict(
                name=t, lineup_from=str(seen.date()), total=[int(lo), int(mid_), int(hi)],
                batting=[dict(name=x.player, plays=round(float(chance.get((t, i), 0)), 2), runs=round(float(x.p_runs)), p30=round(float(x.p_run30), 2), p50=round(float(x.p_run50), 2),
                              top=round(float(best_bat.get(i, 0)), 2), new=bool(x.career_matches < 5))
                         for i, x in zip(p.index, p.itertuples()) if x.p_bats >= 0.5],
                bowling=[dict(name=x.player, plays=round(float(chance.get((t, i), 0)), 2), wkts=round(float(x.p_wickets), 1), p2=round(float(x.p_wkt2), 2),
                              runs4=round(24 * float(x.p_conceded) / max(float(x.p_overs), 6)), kind=kind(i),
                              top=round(float(best_bowl.get(i, 0)), 2))
                         for i, x in sorted(zip(p.index, p.itertuples()), key=lambda q: -q[1].p_wickets) if x.p_bowls >= 0.5]))
        out[m["id"]] = entry
    return out


def update(record, fixtures, now, forecast=predict):
    """Adds results to old predictions and refreshes the ones that are not locked yet."""
    by_id = {m["id"]: m for m in fixtures}
    for key, old in list(record.items()):
        m = by_id.get(key)
        if m is None:
            continue
        if m["date"] != old["date"] and not m["result"] and not old.get("result"):
            if locked(old, now):
                old["note"] = f"Moved to {m['date']}"
            else:
                record.pop(key)          # not locked yet: simply predict it again
            continue
        if m["result"]:
            old.update(result=m["result"], winner=m["winner"], score1=m["score1"], score2=m["score2"])
    horizon = (now + dt.timedelta(days=DAYS_AHEAD)).date()
    todo = [m for m in fixtures if not m["result"] and not locked(m, now) and dt.date.fromisoformat(m["date"]) <= horizon]
    print(f"  {len(todo)} matches to predict")
    if todo:
        for key, entry in forecast(todo).items():
            entry["made"] = now.strftime("%Y-%m-%d %H:%M UTC")
            record[key] = entry
    return record


def wanted_lineups(fixtures, now):
    """Matches of the last ten days whose line-ups neither Cricsheet nor site/lineups.json has."""
    have = set(pd.read_csv(step5_ratings.TABLES / "matches.csv", usecols=["match_id"], dtype=str)["match_id"])
    if lineups.REPORTED.exists():
        have |= {str(m["id"]) for m in json.loads(lineups.REPORTED.read_text(encoding="utf-8"))}
    since = (now - dt.timedelta(days=10)).date()
    return [{k: m[k] for k in ("id", "league", "date", "team1", "team2", "ground", "result")} for m in fixtures
            if m["result"] and m["winner"] and dt.date.fromisoformat(m["date"]) >= since and m["id"] not in have][::-1]


def write_site(record, now, data_until):
    DOCS.mkdir(exist_ok=True)
    keep = sorted(record.values(), key=lambda m: (m["date"], m.get("time", ""), m["id"]))
    today = (now - dt.timedelta(hours=12)).date()
    done = [m for m in keep if m.get("result")]
    judged = [m for m in done if m.get("winner")]
    hit = [(m["win1"] > .5) == (m["winner"] == m["team1"]) for m in judged]
    score = [(m["win1"] - (m["winner"] == m["team1"])) ** 2 for m in judged]
    summary = dict(judged=len(judged), right=int(sum(hit)), brier=round(float(np.mean(score)), 3) if score else None)
    data = dict(updated=now.strftime("%d %b %Y, %H:%M UTC"), data_until=data_until, leagues={k: v[1] for k, v in LEAGUES.items()},
                summary=summary,
                upcoming=[m for m in keep if not m.get("result") and dt.date.fromisoformat(m["date"]) >= today],
                results=[{k: v for k, v in m.items() if k != "teams"}
                         for m in done[::-1]])
    (DOCS / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    shutil.copy(HERE / "site" / "index.html", DOCS / "index.html")
    (DOCS / ".nojekyll").write_text("")
    print(f"  website written: {len(data['upcoming'])} upcoming, {len(done)} finished")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", action="store_true", help="also download new matches and rebuild the tables")
    args = parser.parse_args()
    if args.daily:
        import step1_download
        import step2_build
        import step9_fill_styles
        step1_download.main(refresh=True)
        step2_build.main()
        step9_fill_styles.main()
    contact = os.environ.get("SITE_CONTACT", "").strip() or input("  Email or web page for Wikimedia: ").strip()
    if not re.search(r"\w[.@]\w", contact):
        raise SystemExit("A contact (email or web page) is required by Wikimedia.")
    fixtures = site_fixtures.fetch(f"CricketT20Study/1.0 ({contact}) python-urllib", NOW.date())
    print(f"  {len(fixtures)} matches found on Wikipedia, {sum(not m['result'] for m in fixtures)} still to play")
    if not fixtures:
        raise SystemExit("No fixtures found. The website was left as it is.")
    record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {}
    record.pop("_wanted_lineups", None)
    record = update(record, fixtures, NOW)
    RECORD.parent.mkdir(exist_ok=True)
    # the daily search for line-ups reads "_wanted_lineups" to know which matches to look for
    saved = {"_wanted_lineups": wanted_lineups(fixtures, NOW), **record}
    RECORD.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    until = pd.read_csv(step5_ratings.TABLES / "matches.csv", usecols=["date"])["date"].max()
    write_site(record, NOW, dt.date.fromisoformat(until).strftime("%d %b %Y"))


if __name__ == "__main__":
    main()
