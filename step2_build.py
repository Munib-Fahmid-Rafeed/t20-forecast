"""STEP 2: turn the ball-by-ball match files into simple tables.

Creates these files in the "tables" folder:
  matches.csv   one row per match
  batting.csv   one row per batter per match
  bowling.csv   one row per bowler per match
  lineups.csv   one row per player named in each team
  balls.csv.gz  one row per ball (used later for pace/spin and match simulation)
"""
import csv
import gzip
import json
import zipfile
from pathlib import Path

from step1_download import DATA, HERE, LEAGUES

TABLES = HERE / "tables"

# Teams that changed their name are treated as one team.
RENAMED = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
# Grounds that changed their name are one ground.
SAME_GROUND = {"ENGIE Stadium": "Sydney Showground Stadium", "Docklands Stadium": "Marvel Stadium",
               "Feroz Shah Kotla": "Arun Jaitley Stadium", "Sardar Patel Stadium": "Narendra Modi Stadium"}
# Wickets that count for the bowler.
BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
# The batter left the field but was not dismissed.
NOT_DISMISSED = {"retired hurt", "retired not out"}

MATCH_COLS = ["match_id", "league", "date", "season", "venue", "city", "team1", "team2",
              "toss_winner", "toss_decision", "winner", "result"]
BAT_COLS = ["match_id", "league", "date", "venue", "team", "opponent", "innings", "position",
            "player_id", "player", "runs", "balls", "fours", "sixes", "out"]
BOWL_COLS = ["match_id", "league", "date", "venue", "team", "opponent", "innings",
             "player_id", "player", "balls", "conceded", "wickets"]
LINE_COLS = ["match_id", "league", "date", "team", "player_id", "player"]
BALL_COLS = ["match_id", "innings", "over", "ball", "batter_id", "bowler_id", "non_striker_id",
             "batter_runs", "wides", "noballs", "byes", "legbyes", "total", "wicket", "player_out_id"]


def read_match(match_id, league, game):
    info = game["info"]
    ids = info.get("registry", {}).get("people", {})
    pid = lambda name: ids.get(name, name)
    team_name = lambda t: RENAMED.get(t, t)
    date = str(info["dates"][0])
    teams = [team_name(t) for t in info["teams"]]
    venue = info.get("venue", "")
    # "M Chinnaswamy Stadium, Bengaluru" and "M Chinnaswamy Stadium" are one ground
    venue = venue.split(",")[0].replace(".", "").strip()
    venue = SAME_GROUND.get(venue, venue)
    outcome, toss = info.get("outcome", {}), info.get("toss", {})
    match = [match_id, league, date, info.get("season", ""), venue, info.get("city", ""), teams[0], teams[1],
             team_name(toss.get("winner", "")), toss.get("decision", ""),
             team_name(outcome.get("winner", "")), outcome.get("result", "win")]
    lineups = [[match_id, league, date, team_name(t), pid(p), p]
               for t, names in info.get("players", {}).items() for p in names]
    batting, bowling, balls = [], [], []
    number = 0
    for innings in game.get("innings", []):
        if innings.get("super_over"):
            continue
        number += 1
        team = team_name(innings["team"])
        other = teams[1] if team == teams[0] else teams[0]
        bat, bowl = {}, {}

        def batter(name):
            if name not in bat:
                bat[name] = dict(pos=len(bat) + 1, runs=0, balls=0, fours=0, sixes=0, out=0)
            return bat[name]

        for over in innings.get("overs", []):
            for n, d in enumerate(over["deliveries"], 1):
                runs, extras = d["runs"], d.get("extras", {})
                wide, noball = extras.get("wides", 0), extras.get("noballs", 0)
                b = batter(d["batter"])
                batter(d["non_striker"])
                w = bowl.setdefault(d["bowler"], dict(balls=0, conceded=0, wickets=0))
                b["runs"] += runs["batter"]
                if not wide:
                    b["balls"] += 1
                if runs["batter"] == 4 and not runs.get("non_boundary"):
                    b["fours"] += 1
                if runs["batter"] == 6 and not runs.get("non_boundary"):
                    b["sixes"] += 1
                w["conceded"] += runs["batter"] + wide + noball
                if not wide and not noball:
                    w["balls"] += 1
                kind = out_id = ""
                for wicket in d.get("wickets", []):
                    kind, name = wicket["kind"], wicket["player_out"]
                    out_id = pid(name)
                    if kind not in NOT_DISMISSED:
                        batter(name)["out"] = 1
                    if kind in BOWLER_WICKETS:
                        w["wickets"] += 1
                balls.append([match_id, number, over["over"], n, pid(d["batter"]), pid(d["bowler"]),
                              pid(d["non_striker"]), runs["batter"], wide, noball, extras.get("byes", 0),
                              extras.get("legbyes", 0), runs["total"], kind, out_id])
        for name, s in bat.items():
            batting.append([match_id, league, date, venue, team, other, number, s["pos"], pid(name), name,
                            s["runs"], s["balls"], s["fours"], s["sixes"], s["out"]])
        for name, s in bowl.items():
            bowling.append([match_id, league, date, venue, other, team, number, pid(name), name,
                            s["balls"], s["conceded"], s["wickets"]])
    return match, batting, bowling, lineups, balls


def main():
    TABLES.mkdir(exist_ok=True)
    counts, skipped, seen, total_balls = {}, [], set(), 0
    names = [("matches.csv", MATCH_COLS), ("batting.csv", BAT_COLS), ("bowling.csv", BOWL_COLS),
             ("lineups.csv", LINE_COLS)]
    files = [open(TABLES / n, "w", newline="", encoding="utf-8") for n, _ in names]
    files.append(gzip.open(TABLES / "balls.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=4))
    try:
        writers = [csv.writer(f) for f in files]
        for w, cols in zip(writers, [c for _, c in names] + [BALL_COLS]):
            w.writerow(cols)
        for league, (filename, label) in LEAGUES.items():
            path = DATA / filename
            if not path.exists():
                print(f"  missing, skipped: {label}")
                continue
            done = 0
            with zipfile.ZipFile(path) as z:
                for item in z.namelist():
                    if not item.endswith(".json"):
                        continue
                    match_id = Path(item).stem
                    if match_id in seen:
                        continue
                    try:
                        game = json.loads(z.read(item).decode("utf-8"))
                        match, batting, bowling, lineups, balls = read_match(match_id, league, game)
                    except Exception as error:
                        skipped.append((league, match_id, repr(error)))
                        continue
                    seen.add(match_id)
                    writers[0].writerow(match)
                    for w, rows in zip(writers[1:], (batting, bowling, lineups, balls)):
                        w.writerows(rows)
                    done += 1
                    total_balls += len(balls)
            counts[league] = done
            print(f"  {label:<34}{done:>6} matches", flush=True)
    finally:
        for f in files:
            f.close()
    print(f"  Total: {sum(counts.values())} matches, {total_balls:,} balls, {len(skipped)} files skipped")
    for s in skipped[:10]:
        print("    skipped:", *s)
    if not counts or not sum(counts.values()):
        raise SystemExit("No match files found. Check that the zip files are in the 'data' folder.")


if __name__ == "__main__":
    main()
