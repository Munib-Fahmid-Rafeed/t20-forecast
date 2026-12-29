"""Who is going to play? Learns from each team's own past line-ups.

For every player used in a team's last 14 matches it gives the chance that he plays next,
from how often he started, how recently, and how long the team has been away.

Line-ups that Cricsheet does not have yet can be added in site/lineups.json (from news
reports). They are only used to guess the next line-up, never to rate players, and are
ignored as soon as Cricsheet has the match.
"""
import json
import re
import unicodedata
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd

from step1_download import HERE
from step2_build import RENAMED, TABLES
from step3_form_test import RESULTS

MODEL = HERE / "models" / "lineup_model.txt"
REPORTED = HERE / "site" / "lineups.json"
INPUTS = ["recent_rate", "rate", "last", "last2", "last3", "since", "season_rate", "season_games",
          "rate_since_first", "games", "gap", "pool"]


def describe(history, date):
    """One row per possible player. history: [(date, [player ids])], oldest first."""
    h = [x for x in history if 0 < (date - x[0]).days < 400][-14:]
    n = len(h)
    if n == 0:
        return pd.DataFrame(columns=["player_id"] + INPUTS)
    weight = 0.75 ** np.arange(n - 1, -1, -1)
    season = np.array([(h[-1][0] - x[0]).days < 60 for x in h])
    seen = defaultdict(list)
    for i, (_, players) in enumerate(h):
        for p in set(players):
            seen[p].append(i)
    rows = []
    for p, ix in seen.items():
        i = np.array(ix)
        rows.append((p, weight[i].sum() / weight.sum(), len(i) / n, int(n - 1 in ix), int(n - 2 in ix), int(n - 3 in ix),
                     n - 1 - i.max(), (weight * season)[i].sum() / (weight * season).sum(), season.sum(),
                     len(i) / (n - i.min()), n, (date - h[-1][0]).days, len(seen)))
    return pd.DataFrame(rows, columns=["player_id"] + INPUTS)


def histories(names, matches):
    """{(league, team): [(date, [player ids], match_id)]}, oldest first."""
    when = matches.set_index("match_id")["date"]
    n = names.assign(when=names["match_id"].map(when)).dropna(subset=["when"])
    out = defaultdict(list)
    for (league, team, date, mid), g in n.groupby(["league", "team", "when", "match_id"], sort=True)["player_id"]:
        out[(league, team)].append((date, list(g), mid))
    return out


# ------------------------------------------------------------ line-ups from news reports
def plain(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", text.replace("-", " ")).split()


def full_names():
    """{player_id: full name} from the Wikipedia titles, to tell Finn Allen from Fabian Allen."""
    path = TABLES / "styles.csv"
    if not path.exists():
        return {}
    s = pd.read_csv(path, usecols=["player_id", "page"], keep_default_na=False)
    return {r.player_id: plain(re.sub(r"\(.*?\)", "", r.page)) for r in s.itertuples() if r.page}


def match_name(name, known, full=None):
    """Finds 'Jake Fraser-McGurk' as 'J Fraser-McGurk'. known: {player_id: Cricsheet name}."""
    want = plain(name)
    if not want:
        return None
    if full:
        same = [i for i in known if full.get(i) == want]
        if len(same) == 1:
            return same[0]
    exact = [i for i, k in known.items() if plain(k) == want]
    if len(exact) == 1:
        return exact[0]
    good = []
    for i, k in known.items():
        have = plain(k)
        if len(have) < 2 or len(want) < 2:
            continue
        family = 0
        while family < min(len(have), len(want)) and have[-1 - family] == want[-1 - family]:
            family += 1
        if not family:
            continue
        first = have[0]
        initials = len(first) <= 4 and k.split()[0].isupper()
        # Cricsheet's initials can include a middle name, or start with one he does not use
        if first == want[0] or (initials and first[0] == want[0][0]):
            good.append((2 + family, i))
        elif initials and want[0][0] in first:
            good.append((1 + family, i))
    good.sort(reverse=True)
    if good and (len(good) == 1 or good[0][0] > good[1][0]):
        return good[0][1]
    return None


def reported_lineups(names, matches):
    """Reads site/lineups.json. Returns extra histories and a list of problems."""
    if not REPORTED.exists():
        return {}, []
    have = set(matches["match_id"])
    extra, problems, full = defaultdict(list), [], full_names()
    recent = names["match_id"].map(matches.set_index("match_id")["date"]) >= matches["date"].max() - pd.Timedelta(days=900)
    recent = names[recent]
    everyone = recent.drop_duplicates("player_id").set_index("player_id")["player"].to_dict()
    for m in json.loads(REPORTED.read_text(encoding="utf-8")):
        if str(m["id"]) in have:
            continue
        for team, players in m["teams"].items():
            cric = RENAMED.get(team, team)
            own = recent[(recent["team"] == cric) & (recent["league"] == m["league"])].drop_duplicates("player_id")
            league = recent[recent["league"] == m["league"]].drop_duplicates("player_id")
            pools = [own.set_index("player_id")["player"].to_dict(), league.set_index("player_id")["player"].to_dict(), everyone]
            ids, missing = [], []
            # a full name that fits exactly one player anywhere beats a guess from initials
            for p in players:
                found = next((x for x in (match_name(p, pool, full) for pool in pools) if x), None)
                if found and found not in ids:
                    ids.append(found)
                else:
                    missing.append(p)
                    ids.append("new:" + p)      # not known yet: rated like a newcomer in this team
            if own.empty or not 11 <= len(players) <= 13 or len(missing) > 3:
                problems.append(f"{m['id']} {team}: ignored ({len(players)} names, not recognised: {', '.join(missing) or 'none'})")
                continue
            if missing:
                problems.append(f"{m['id']} {team}: treated as newcomers: {', '.join(missing)}")
            extra[(m["league"], cric)].append((pd.Timestamp(m["date"]), ids, str(m["id"])))
    return extra, problems


# ------------------------------------------------------------------------------ use
class Selector:
    def __init__(self, names, matches):
        self.model = lgb.Booster(model_file=str(MODEL))
        self.past = histories(names, matches)
        extra, self.problems = reported_lineups(names, matches)
        for key, games in extra.items():
            self.past[key] = sorted(self.past.get(key, []) + games, key=lambda g: g[0])

    def likely(self, league, team, date, bowls):
        """Chances of playing, best guess of the XI, and the date of the last known line-up.

        bowls: {player_id: balls he usually bowls}, so that the XI has enough bowling.
        """
        games = [(d, p) for d, p, _ in self.past.get((league, team), []) if d < date]
        t = describe(games, date)
        if len(t) < 11:
            return None
        t["chance"] = self.model.predict(t[INPUTS].astype(float))
        t = t.sort_values(["chance", "recent_rate"], ascending=False).reset_index(drop=True)
        xi = list(t["player_id"][:11])
        rest = [p for p in t["player_id"][11:]]
        bowler = lambda p: bowls.get(p, 0) >= 9
        while sum(map(bowler, xi)) < 5 and any(map(bowler, rest)):
            come = next(p for p in rest if bowler(p))
            go = next((p for p in reversed(xi) if not bowler(p)), None)
            if go is None:
                break
            xi[xi.index(go)] = come
            rest.remove(come)
        return dict(zip(t["player_id"], t["chance"])), xi, games[-1][0]


def main():
    """Trains the model and compares it with 'same XI as last match'."""
    matches = pd.read_csv(TABLES / "matches.csv", dtype={"match_id": str}, parse_dates=["date"], keep_default_na=False)
    names = pd.read_csv(TABLES / "lineups.csv", dtype=str)
    rows = []
    for (league, team), games in histories(names, matches).items():
        for k in range(3, len(games)):
            date, xi, mid = games[k]
            if date < pd.Timestamp("2016-01-01") or not 11 <= len(xi) <= 13:
                continue
            for missing in (0, 2):              # also practise with the last two matches unknown
                if k - missing < 3:
                    continue
                t = describe([(d, p) for d, p, _ in games[:k - missing]], date)
                if len(t) < 11:
                    continue
                rows.append(t.assign(y=t["player_id"].isin(xi).astype(int), key=f"{mid}{team}", date=date, league=league, missing=missing))
    d = pd.concat(rows, ignore_index=True)
    d[INPUTS] = d[INPUTS].astype(float)
    fit = lambda x: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=200,
                                       random_state=0, verbose=-1).fit(x[INPUTS], x["y"])
    split = pd.Timestamp("2024-10-12")
    new = d[d["date"] >= split].copy()
    new["chance"] = fit(d[d["date"] < split]).predict_proba(new[INPUTS])[:, 1]
    lines = ["LINE-UP MODEL", "Players right out of 11, matches since 12 Oct 2024, last known match within 30 days", "",
             f"  {'':<10}{'Up-to-date data':>30}{'Last two matches missing':>32}",
             f"  {'League':<10}{'same as last':>16}{'model':>14}{'same as last':>18}{'model':>14}"]
    def right(x):
        last = x[x["last"] == 1].groupby("key")["y"].mean().mean() * 11
        top = x.sort_values(["key", "chance"], ascending=[True, False]).groupby("key").head(11)
        return last, top.groupby("key")["y"].sum().mean()
    near = new[new["gap"] <= 30]
    for league in ["all"] + sorted(near["league"].unique()):
        x = near if league == "all" else near[near["league"] == league]
        a, b = right(x[x["missing"] == 0]), right(x[x["missing"] == 2])
        lines.append(f"  {league:<10}{a[0]:>16.2f}{a[1]:>14.2f}{b[0]:>18.2f}{b[1]:>14.2f}")
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "lineup_model.txt").write_text(text, encoding="utf-8")
    fit(d).booster_.save_model(str(MODEL))


if __name__ == "__main__":
    main()
