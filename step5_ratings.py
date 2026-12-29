"""STEP 5: rate every batter, bowler, ground and league, match by match.

For each match this uses ONLY earlier days, so a forecast never sees the future.

  batting rating 1.10 = scores 10% faster than an average batter would,
                        against the same bowlers, on the same ground, in the same overs
  bowling rating 0.90 = concedes 10% less than an average bowler would
  "out" ratings work the same way for the chance of a wicket on each ball

If step 9 has been run, it also learns each batter's record against pace and against
spin, how each bowling type does against left- and right-handers, and which grounds
help spinners. Small samples are pulled back to the player's overall level.

The output has one row for every player named in every team.
"""
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from step2_build import TABLES

YEAR = 365.0
SETTINGS = dict(
    half_runs=2 * YEAR,    # from the form test: scoring speed fades over 2 years
    half_out=4 * YEAR,     # ... and getting out over 4 years
    half_league=1 * YEAR,  # league scoring changes faster
    half_ground=1.5 * YEAR,  # chosen on matches before Oct 2024
    k_runs=150.0,          # evidence (in expected runs) before we half-trust a player's own figure
    k_out=8.0,             # the same, in expected wickets
    k_ground_runs=700.0,
    k_ground_out=60.0,
    k_split_runs=250.0,    # evidence before we half-trust "better against spin than pace"
    k_split_out=15.0,
    k_usage=6.0,           # matches, for "how many balls does he usually face or bowl"
)
SAME_TEAM_DAYS = 400
PHASE = np.array([0] * 6 + [1] * 10 + [2] * 84)  # powerplay, middle, death
PHASE_SHARE = (0.3, 0.5, 0.2)


def position_group(p):
    return 0 if p <= 2.5 else 1 if p <= 3.5 else 2 if p <= 5.5 else 3 if p <= 7.5 else 4


def load_tables():
    text = {"match_id": str, "player_id": str}
    matches = pd.read_csv(TABLES / "matches.csv", dtype=text, parse_dates=["date"], keep_default_na=False)
    bat = pd.read_csv(TABLES / "batting.csv", dtype=text)
    bowl = pd.read_csv(TABLES / "bowling.csv", dtype=text)
    names = pd.read_csv(TABLES / "lineups.csv", dtype=text)
    balls = pd.read_csv(TABLES / "balls.csv.gz", dtype={"match_id": str, "batter_id": str, "bowler_id": str,
                                                      "wicket": str, "player_out_id": str}, keep_default_na=False,
                        usecols=["match_id", "over", "batter_id", "bowler_id", "batter_runs",
                                 "wides", "wicket"])
    return matches, bat, bowl, names, balls


def load_types():
    """Chance of being a spinner, exact type and batting hand for each player (from step 9)."""
    path = TABLES / "bowling_types.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path, keep_default_na=False)
    return {r.player_id: (float(r.spin_chance), r.detail, r.batting_hand) for r in t.itertuples()}


def pair_table(balls):
    """Runs, balls and wickets for each batter against each bowler, per phase of a match."""
    b = balls[balls["wides"] == 0].copy()
    b["phase"] = PHASE[np.minimum(b["over"].values, 99)]
    b["out"] = b["wicket"].isin(["bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"]).astype(int)
    b["n"] = 1
    g = b.groupby(["match_id", "batter_id", "bowler_id", "phase"], sort=False)[["n", "batter_runs", "out"]].sum()
    out = defaultdict(list)
    for (m, x, y, ph), n, r, o in zip(g.index, g["n"].values, g["batter_runs"].values, g["out"].values):
        out[m].append((x, y, ph, int(n), int(r), int(o)))
    return out


class Fading:
    """Totals that lose weight as time passes."""

    def __init__(self, half, size):
        self.half, self.zero, self.d = half, (0.0,) * size, {}

    def get(self, key, day):
        s = self.d.get(key)
        if s is None:
            return self.zero
        f = 0.5 ** ((day - s[0]) / self.half)
        return tuple(v * f for v in s[1])

    def add(self, key, day, values):
        self.d[key] = (day, tuple(a + b for a, b in zip(self.get(key, day), values)))


def build_features(tables=None, **changes):
    c = dict(SETTINGS, **changes)
    matches, bat, bowl, names, balls = tables if tables is not None else load_tables()
    pairs = pair_table(balls)
    types = load_types()
    nothing = (0.4, "", "")
    split_r, split_o = Fading(c["half_runs"] * 2, 2), Fading(c["half_out"], 2)   # (batter, spin or pace)
    hand_r, hand_o = Fading(c["half_out"], 2), Fading(c["half_out"], 2)          # (bowling type, batting hand)
    turn_r, turn_o = Fading(c["half_ground"], 2), Fading(c["half_ground"], 2)    # (ground, spin or pace)
    bat_rows, bowl_rows, teams = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in bat.itertuples():
        bat_rows[r.match_id][r.player_id] = r
    for r in bowl.itertuples():
        bowl_rows[r.match_id][r.player_id] = r
    for r in names.itertuples():
        teams[r.match_id].setdefault(r.team, {})[r.player_id] = r.player

    par = Fading(c["half_league"], 3)          # (league, phase): balls, runs, wickets
    ground_r, ground_o = Fading(c["half_ground"], 2), Fading(c["half_ground"], 2)
    br, bo = Fading(c["half_runs"], 2), Fading(c["half_out"], 2)   # batter: actual, expected
    wr, wo = Fading(c["half_runs"], 2), Fading(c["half_out"], 2)   # bowler: actual, expected
    use = Fading(c["half_out"], 6)   # matches, times batted, balls faced, balls bowled, runs ratio actual, expected
    inn = Fading(c["half_league"], 2)          # (league, position group): innings, runs
    home = Fading(c["half_ground"], 1)
    last_pos, recent, last_day = defaultdict(list), defaultdict(list), {}
    experience, league_exp = defaultdict(float), defaultdict(float)
    out = []

    def par_rate(league, ph, day):
        n0, r0, o0 = par.get(("all", ph), day)
        base_r, base_o = (r0 + 1.2 * 300) / (n0 + 300), (o0 + 0.05 * 300) / (n0 + 300)
        n, r, o = par.get((league, ph), day)
        return (r + 600 * base_r) / (n + 600), (o + 600 * base_o) / (n + 600)

    def kind(p):
        spin, detail, _ = types.get(p, nothing)
        return detail or ("spin" if spin > 0.85 else "pace" if spin < 0.15 else "")

    def shrunk(store, key, day, k, prior):
        a, e = store.get(key, day)
        return (a + k * prior) / (e + k)

    for date, today in matches.sort_values(["date", "match_id"]).groupby("date", sort=True):
        day = date.toordinal()
        updates = []
        for m in today.itertuples():
            sides = teams.get(m.match_id, {})
            if len(sides) != 2:
                continue
            league, venue = m.league, m.venue
            pr = [par_rate(league, ph, day) for ph in range(3)]
            g_r = shrunk(ground_r, venue, day, c["k_ground_runs"], 1.0)
            g_o = shrunk(ground_o, venue, day, c["k_ground_out"], 1.0)
            rate = {}
            for team, players in sides.items():
                # a newcomer starts from his team's usual level, not from the world average
                t = ("team", team)
                tb = (shrunk(br, t, day, 600, 1.0), shrunk(bo, t, day, 30, 1.0))
                tw = (shrunk(wr, t, day, 600, 1.0), shrunk(wo, t, day, 30, 1.0))
                for p in players:
                    u = use.get(p, day)
                    pos = last_pos[p][-10:]
                    k = c["k_usage"]
                    bats, bowls = u[1], u[3]
                    rate[p] = dict(
                        b_sr=shrunk(br, p, day, c["k_runs"], tb[0]), b_out=shrunk(bo, p, day, c["k_out"], tb[1]),
                        w_sr=shrunk(wr, p, day, c["k_runs"], tw[0]), w_out=shrunk(wo, p, day, c["k_out"], tw[1]),
                        matches=u[0], pos=float(np.mean(pos)) if pos else np.nan,
                        faced=(u[2] + k * 10.0) / (u[0] + k), bowled=(bowls + k * 8.0) / (u[0] + k),
                        bat_rate=(bats + 2 * 0.7) / (u[0] + 2),
                        spin=types.get(p, nothing)[0], kind=kind(p), hand=types.get(p, nothing)[2],
                        rpi=(u[4] + k) / (u[5] + k), bat_e=br.get(p, day)[1], bowl_e=wr.get(p, day)[1])
                for p in players:
                    x = rate[p]
                    for name, store, base, k in (("r", split_r, x["b_sr"], c["k_split_runs"]),
                                                 ("o", split_o, x["b_out"], c["k_split_out"])):
                        x["s" + name] = shrunk(store, (p, "spin"), day, k, base) / base
                        x["p" + name] = shrunk(store, (p, "pace"), day, k, base) / base
            helps = {t: (shrunk(turn_r, (venue, t), day, 500, 1.0), shrunk(turn_o, (venue, t), day, 30, 1.0))
                     for t in ("spin", "pace")}
            hands = {}

            def by_hand(bowling_kind, batting_hand):
                key = (bowling_kind, batting_hand)
                if key not in hands:
                    hands[key] = (shrunk(hand_r, key, day, 1500, 1.0), shrunk(hand_o, key, day, 80, 1.0)) \
                        if bowling_kind and batting_hand else (1.0, 1.0)
                return hands[key]

            for team, players in sides.items():
                other = next(x for x in sides if x != team)
                foe = [rate[q] for q in sides[other]]
                bw = sum(f["bowled"] for f in foe)
                fw = sum(f["faced"] for f in foe)
                attack_sr = sum(f["bowled"] * f["w_sr"] for f in foe) / bw
                attack_out = sum(f["bowled"] * f["w_out"] for f in foe) / bw
                bat_sr = sum(f["faced"] * f["b_sr"] for f in foe) / fw
                bat_out = sum(f["faced"] * f["b_out"] for f in foe) / fw
                own_total = sum(rate[q]["bowled"] for q in players)
                hm, h_all = home.get((team, venue), day)[0], home.get(team, day)[0]
                spin_share = sum(f["bowled"] * f["spin"] for f in foe) / bw
                ground_type = [spin_share * helps["spin"][i] + (1 - spin_share) * helps["pace"][i] for i in (0, 1)]
                for p in players:
                    x = rate[p]
                    # as a batter: his splits, weighted by the overs these bowlers usually bowl
                    match_r = sum(f["bowled"] * f["w_sr"] * (f["spin"] * x["sr"] + (1 - f["spin"]) * x["pr"]) for f in foe) / bw / attack_sr
                    match_o = sum(f["bowled"] * f["w_out"] * (f["spin"] * x["so"] + (1 - f["spin"]) * x["po"]) for f in foe) / bw / attack_out
                    hb = [sum(f["bowled"] * by_hand(f["kind"], x["hand"])[i] for f in foe) / bw for i in (0, 1)]
                    # as a bowler: how these batters do against his type
                    s = x["spin"]
                    vs_r = sum(f["faced"] * f["b_sr"] * (s * f["sr"] + (1 - s) * f["pr"]) for f in foe) / fw / bat_sr
                    vs_o = sum(f["faced"] * f["b_out"] * (s * f["so"] + (1 - s) * f["po"]) for f in foe) / fw / bat_out
                    hw = [sum(f["faced"] * by_hand(x["kind"], f["hand"])[i] for f in foe) / fw for i in (0, 1)]
                    own_ground = [s * helps["spin"][i] + (1 - s) * helps["pace"][i] for i in (0, 1)]
                    mates = [rate[q] for q in players if q != p]
                    mw = sum(f["faced"] for f in mates)
                    grp = position_group(x["pos"]) if x["pos"] == x["pos"] else 4
                    n0, r0 = inn.get(("all", grp), day)
                    n1, r1 = inn.get((league, grp), day)
                    par_runs = (r1 + 60 * (r0 + 15 * 20) / (n0 + 20)) / (n1 + 60)
                    rc = recent[p][-5:]
                    f_a, f_e = sum(v[0] for v in rc), sum(v[1] for v in rc)
                    b, w = bat_rows[m.match_id].get(p), bowl_rows[m.match_id].get(p)
                    mix_r = sum(s * v[0] for s, v in zip(PHASE_SHARE, pr))
                    mix_o = sum(s * v[1] for s, v in zip(PHASE_SHARE, pr))
                    out.append((
                        m.match_id, league, date, venue, team, other, p, players[p],
                        mix_r, mix_o, par_runs, x["pos"], g_r, g_o,
                        x["b_sr"], x["b_out"], x["rpi"], x["faced"], x["bat_rate"], x["matches"], x["bat_e"],
                        x["w_sr"], x["w_out"], x["bowled"], x["bowled"] / own_total, x["bowl_e"],
                        attack_sr, attack_out, bat_sr, bat_out,
                        sum(f["faced"] * f["b_sr"] for f in mates) / mw,
                        sum(f["faced"] * f["b_out"] for f in mates) / mw,
                        (hm + 0.5) / (h_all + 5), min(day - last_day.get(p, day - 400), 400),
                        league_exp[(p, league)] / (experience[p] + 1), experience[p],
                        (f_a + 30) / (f_e + 30) if rc else np.nan,
                        spin_share, x["sr"], x["pr"], x["so"], x["po"], match_r, match_o, hb[0], hb[1], *ground_type,
                        s, vs_r, vs_o, hw[0], hw[1], *own_ground,
                        b is not None, b.runs if b is not None else np.nan, b.balls if b is not None else np.nan,
                        b.position if b is not None else np.nan, b.innings if b is not None else np.nan,
                        w is not None and w.balls > 0,
                        w.wickets if w is not None else np.nan, w.conceded if w is not None else np.nan,
                        w.balls if w is not None else np.nan))
            updates.append((m, sides, pr, g_r, g_o, rate))

        # learn from today's matches only after all of today's forecasts are made
        for m, sides, pr, g_r, g_o, rate in updates:
            team_of = {p: t for t, ps in sides.items() for p in ps}
            avg = dict(b_sr=1.0, b_out=1.0, w_sr=1.0, w_out=1.0)
            tot = defaultdict(lambda: [0.0] * 4)
            for x, y, ph, n, r, o in pairs.get(m.match_id, ()):
                X, Y = rate.get(x, avg), rate.get(y, avg)
                er, eo = n * pr[ph][0], n * pr[ph][1]
                full_r, full_o = er * g_r * X["b_sr"] * Y["w_sr"], eo * g_o * X["b_out"] * Y["w_out"]
                spin = types.get(y, nothing)[0]
                for t, share in (("spin", spin), ("pace", 1 - spin)):
                    if share > 0:
                        split_r.add((x, t), day, (share * r, share * er * g_r * Y["w_sr"]))
                        split_o.add((x, t), day, (share * o, share * eo * g_o * Y["w_out"]))
                        turn_r.add((m.venue, t), day, (share * r, share * full_r))
                        turn_o.add((m.venue, t), day, (share * o, share * full_o))
                key = (kind(y), types.get(x, nothing)[2])
                if key[0] and key[1]:
                    hand_r.add(key, day, (r, full_r))
                    hand_o.add(key, day, (o, full_o))
                for key, val in ((("b", x), (r, er * g_r * Y["w_sr"], o, eo * g_o * Y["w_out"])),
                                 (("w", y), (r, er * g_r * X["b_sr"], o, eo * g_o * X["b_out"])),
                                 (("g",), (r, er * X["b_sr"] * Y["w_sr"], o, eo * X["b_out"] * Y["w_out"])),
                                 (("p", ph), (n, r, o, 0))):
                    s = tot[key]
                    for i, v in enumerate(val):
                        s[i] += v
            for key, s in tot.items():
                if key[0] == "p":
                    par.add(("all", key[1]), day, s[:3])
                    par.add((m.league, key[1]), day, s[:3])
                elif key[0] == "g":
                    ground_r.add(m.venue, day, s[:2])
                    ground_o.add(m.venue, day, s[2:])
                else:
                    a, b = (br, bo) if key[0] == "b" else (wr, wo)
                    a.add(key[1], day, s[:2])
                    b.add(key[1], day, s[2:])
                    t = ("team", team_of.get(key[1]))
                    a.add(t, day, s[:2])
                    b.add(t, day, s[2:])
                    if key[0] == "b":
                        recent[key[1]].append((s[0], s[1]))
            if not pairs.get(m.match_id):
                continue
            for team, players in sides.items():
                home.add((team, m.venue), day, (1,))
                home.add(team, day, (1,))
                for p in players:
                    b, w = bat_rows[m.match_id].get(p), bowl_rows[m.match_id].get(p)
                    a = e = 0.0
                    if b is not None:
                        grp = position_group(b.position)
                        n1, r1 = inn.get((m.league, grp), day)
                        n0, r0 = inn.get(("all", grp), day)
                        a, e = 1.0, (r1 + 60 * (r0 + 300) / (n0 + 20)) / (n1 + 60) * g_r
                        a, e = b.runs / max(e, 1.0), 1.0
                        last_pos[p].append(b.position)
                    use.add(p, day, (1, b is not None, b.balls if b is not None else 0,
                                     w.balls if w is not None else 0, a, e))
                    experience[p] += 1
                    league_exp[(p, m.league)] += 1
                    last_day[p] = day
            for b in bat_rows[m.match_id].values():
                grp = position_group(b.position)
                inn.add((m.league, grp), day, (1, b.runs))
                inn.add(("all", grp), day, (1, b.runs))
    return pd.DataFrame(out, columns=COLUMNS)


COLUMNS = ["match_id", "league", "date", "venue", "team", "opponent", "player_id", "player",
           "league_rate", "league_out", "position_runs", "position", "ground_runs", "ground_out",
           "bat_rating", "bat_out_rating", "innings_rating", "balls_faced", "bat_chance", "weight_matches", "bat_evidence",
           "bowl_rating", "bowl_out_rating", "balls_bowled", "bowl_share", "bowl_evidence",
           "attack_rating", "attack_out", "opp_bat_rating", "opp_bat_out", "mates_rating", "mates_out",
           "home", "rest_days", "league_share", "career_matches", "form",
           "spin_share", "vs_spin", "vs_pace", "out_vs_spin", "out_vs_pace", "match_up", "match_up_out",
           "hand_up", "hand_up_out", "ground_type", "ground_type_out",
           "is_spin", "their_match_up", "their_match_up_out", "their_hand_up", "their_hand_up_out",
           "ground_helps", "ground_helps_out",
           "batted", "runs", "balls", "actual_position", "innings", "bowled", "wickets", "conceded", "bowled_balls"]


def main():
    f = build_features()
    f.to_csv(TABLES / "player_features.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
    print(f"  {len(f):,} player rows from {f['match_id'].nunique():,} matches")


if __name__ == "__main__":
    main()
