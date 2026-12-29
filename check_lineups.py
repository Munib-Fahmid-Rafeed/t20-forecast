"""Checks site/lineups.json before it is published. Needs no downloads."""
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Wikipedia season pages carry no line-ups; the other two do not allow automated use
NOT_SOURCES = ("wikipedia.org", "cricinfo.com", "cricbuzz.com")
LEAGUES = {"t20i", "ipl", "psl", "bpl", "bbl", "ntb", "sma"}


def problems():
    try:
        games = json.loads((HERE / "site" / "lineups.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"cannot read the file: {error}"]
    if not isinstance(games, list):
        return ["the file must be a list of matches"]
    bad, seen = [], set()
    for g in games:
        name = str(g.get("id"))
        say = lambda text: bad.append(f"match {name}: {text}")
        if set(g) != {"id", "league", "date", "teams", "sources"}:
            say("needs exactly id, league, date, teams and sources")
            continue
        if name in seen:
            say("is listed twice")
        seen.add(name)
        if g["league"] not in LEAGUES:
            say(f"unknown league {g['league']}")
        try:
            dt.date.fromisoformat(g["date"])
        except (TypeError, ValueError):
            say("the date must look like 2026-12-30")
        if len(g["teams"]) != 2:
            say("needs two teams")
        everyone = []
        for team, players in g["teams"].items():
            if not 11 <= len(players) <= 13:
                say(f"{team} has {len(players)} players")
            if any(not isinstance(p, str) or not 3 <= len(p) <= 40 or any(c in p for c in "<>(){}[]*/") for p in players):
                say(f"{team} has a name that is not a plain name")
            everyone += players
        if len(set(everyone)) != len(everyone):
            say("the same player appears twice")
        if any(site in s for s in g["sources"] for site in NOT_SOURCES):
            say("uses a website that does not count as a source")
        if len({s.split("/")[2] for s in g["sources"] if s.startswith("https://") and s.count("/") > 2}) < 2:
            say("needs links from two different websites")
    return bad


if __name__ == "__main__":
    found = problems()
    print("\n".join(found) or "All good.")
    sys.exit(bool(found))
