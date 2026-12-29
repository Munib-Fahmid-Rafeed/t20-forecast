"""STEP 3: how much should recent form count?

For every past innings we forecast the player using only earlier matches:

    forecast level = overall level + weight x (recent level - overall level)

A level of 1.10 means 10% better than par. Par is the normal figure for that league,
ground, batting position and time, so a strike rate of 150 is not treated the same
in the IPL and in Mirpur.

The settings are chosen on the older matches and then checked on the newest 25%,
which are not used for choosing anything.
"""
import math

import numpy as np
import pandas as pd

from step1_download import HERE
from step2_build import TABLES

RESULTS = HERE / "results"
DAY = np.timedelta64(1, "D")
PAR_HALF_LIFE = 365.0            # days: how fast league scoring is allowed to change
HALF_LIVES = [365, 730, 1460, 1e9]  # days: how fast a player's own old matches fade
WINDOWS = [5, 10, 20]            # "recent form" = last 5, 10 or 20 innings
FORM_DAYS = 180                  # ... and never older than this
WEIGHTS = np.round(np.arange(0, 1.01, 0.05), 2)
MIN_HISTORY = 10                 # innings a player needs before we test on him


def position_group(p):
    return np.select([p <= 2, p == 3, p <= 5, p <= 7], [1, 2, 3, 4], 5)


def add_par(df, group):
    """Expected figure for each row, using only matches from earlier days."""
    dates = df["date"].values.astype("datetime64[D]")
    y, x = df["y"].values.astype(float), df["x"].values.astype(float)
    lg, vn, gr = df["league"].values, df["venue"].values, group
    store = {}
    par = np.full(len(df), np.nan)

    def read(key, day, half):
        s = store.get(key)
        if s is None:
            return 0.0, 0.0
        f = 0.5 ** ((day - s[2]) / DAY / half)
        return s[0] * f, s[1] * f

    def write(key, day, half, a, b):
        a0, b0 = read(key, day, half)
        store[key] = (a0 + a, b0 + b, day)

    edges = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1], True])
    unit = float(np.median(x))
    for i0, i1 in zip(edges[:-1], edges[1:]):
        day = dates[i0]
        rows = range(i0, i1)
        for i in rows:
            a, b = read(("all", gr[i]), day, PAR_HALF_LIFE)
            if b < 50 * unit:
                continue
            base = a / b
            a, b = read(("lg", lg[i], gr[i]), day, PAR_HALF_LIFE)
            base = (a + 100 * unit * base) / (b + 100 * unit)
            a, b = read(("ven", vn[i]), day, 3 * PAR_HALF_LIFE)
            pull = 150 * unit * base      # a ground needs many innings before we trust it
            par[i] = base * (a + pull) / (b + pull)
        for i in rows:
            write(("all", gr[i]), day, PAR_HALF_LIFE, y[i], x[i])
            write(("lg", lg[i], gr[i]), day, PAR_HALF_LIFE, y[i], x[i])
            if par[i] == par[i]:
                write(("ven", vn[i]), day, 3 * PAR_HALF_LIFE, y[i], x[i] * par[i])
    return par * x


def add_history(df):
    """Per player: faded career totals and recent totals, before each innings."""
    out = {f"A{h}": np.zeros(len(df)) for h in range(len(HALF_LIVES))}
    out.update({f"E{h}": np.zeros(len(df)) for h in range(len(HALF_LIVES))})
    for n in WINDOWS:
        out[f"ra{n}"], out[f"re{n}"] = np.zeros(len(df)), np.zeros(len(df))
    out["n"] = np.zeros(len(df))
    dates = df["date"].values.astype("datetime64[D]")
    y, e = df["y"].values.astype(float), df["exp"].values
    for idx in df.groupby("player_id", sort=False).indices.values():
        d, yy, ee = dates[idx], y[idx], e[idx]
        gap = np.r_[0, (d[1:] - d[:-1]) / DAY]
        for h, half in enumerate(HALF_LIVES):
            a = b = 0.0
            for k, i in enumerate(idx):
                f = 0.5 ** (gap[k] / half)
                a, b = a * f, b * f
                out[f"A{h}"][i], out[f"E{h}"][i] = a, b
                a, b = a + yy[k], b + ee[k]
        cy, ce = np.r_[0, np.cumsum(yy)], np.r_[0, np.cumsum(ee)]
        pos = np.arange(len(idx))
        first = np.searchsorted(d, d - FORM_DAYS * DAY)
        for n in WINDOWS:
            start = np.maximum(np.maximum(pos - n, 0), np.minimum(first, pos))
            out[f"ra{n}"][idx], out[f"re{n}"][idx] = cy[pos] - cy[start], ce[pos] - ce[start]
        out["n"][idx] = pos
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def deviance(y, mu):
    """Forecast error suited to counts such as runs and wickets. Lower is better."""
    mu = np.maximum(mu, 1e-9)
    ylog = np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0.0)
    return 2 * (ylog - (y - mu))


def level(d, h, pull):
    return (d[f"A{h}"].values + pull) / (d[f"E{h}"].values + pull)


def forecast(d, h, pull, n, w):
    base = level(d, h, pull)
    if w < 0:  # sliding weight: the more recent evidence there is, the more we trust it
        w = d[f"re{n}"].values / (d[f"re{n}"].values - w)
    recent = np.where(d[f"re{n}"] > 0, d[f"ra{n}"] / np.maximum(d[f"re{n}"], 1e-9), base)
    return np.maximum(base + w * (recent - base), 0.02) * d["exp"].values


def run_test(df, title, unit_word, say, lower_is_better=False):
    df = df[df["exp"] > 0].copy()
    df = add_history(df)
    typical = df["exp"].median()
    pulls = [typical * m for m in (5, 10, 20, 40, 80)]
    use = df[(df["n"] >= MIN_HISTORY) & (df["re5"] > 0)].copy()
    if len(use) < 500:
        say(f"\n{title}: not enough data")
        return
    cut = use["date"].quantile(0.75)
    old, new = use[use["date"] < cut], use[use["date"] >= cut]
    yo, yn = old["y"].values.astype(float), new["y"].values.astype(float)

    # best settings for every weight, chosen on the older matches only
    best = {}
    for w in WEIGHTS:
        for n in (WINDOWS if w > 0 else WINDOWS[:1]):
            for h in range(len(HALF_LIVES)):
                for pull in pulls:
                    s = deviance(yo, forecast(old, h, pull, n, w)).mean()
                    if w not in best or s < best[w][0]:
                        best[w] = (s, h, pull, n)
    chosen = min(best, key=lambda w: best[w][0])

    say(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    say(f"Chosen on {len(old):,} older innings, checked on {len(new):,} newer ones "
        f"(from {cut:%d %b %Y}).")
    none = deviance(yn, forecast(new, *best[0.0][1:], 0.0))
    par = deviance(yn, new["exp"].values)
    say(f"\n  {'Weight on recent form':<30}{'Error on newer matches':>24}{'vs no form':>14}")
    say(f"  {'(everyone is average)':<30}{par.mean():>24.4f}{100 * (par.mean() / none.mean() - 1):>+13.2f}%")
    for w in sorted({0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, float(chosen)}):
        e = deviance(yn, forecast(new, *best[w][1:], w)).mean()
        mark = "  <- chosen on older matches" if w == chosen else ""
        say(f"  {w:<30.0%}{e:>24.4f}{100 * (e / none.mean() - 1):>+13.2f}%{mark}")
    say("  (minus = better than ignoring form, plus = worse)")

    _, h, pull, n = best[chosen]
    fade = "never" if HALF_LIVES[h] > 1e6 else f"{HALF_LIVES[h] / 365:.0f} year(s)"
    say(f"\n  Best weight on form: {chosen:.0%}" + (f", using the last {n} innings" if chosen else ""))
    say(f"  A player's old matches lose half their weight every: {fade}")

    # second version: the weight grows with the amount of recent evidence
    slide = min((deviance(yo, forecast(old, hh, pp, nn, -k * typical)).mean(), hh, pp, nn, -k * typical)
                for hh in range(len(HALF_LIVES)) for pp in pulls for nn in WINDOWS
                for k in (5, 10, 20, 40, 80, 160, 320, 640))
    e = deviance(yn, forecast(new, *slide[1:]))
    seen = new[f"re{slide[3]}"].values
    say(f"  Sliding weight (more recent innings = more trust): "
        f"{100 * (e.mean() / none.mean() - 1):+.2f}% vs no form, "
        f"average weight {np.mean(seen / (seen - slide[4])):.0%}")

    # is the gain real, or luck? resample whole players
    gain = none - deviance(yn, forecast(new, h, pull, n, chosen))
    codes, _ = pd.factorize(new["player_id"])
    tot, cnt = np.bincount(codes, gain), np.bincount(codes)
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(1000):
        k = rng.integers(0, len(tot), len(tot))
        boot.append(tot[k].sum() / cnt[k].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5]) / none.mean() * 100
    if chosen == 0:
        say("  Form did not improve the forecast, so no gain to check.")
    else:
        verdict = ("a real gain" if lo > 0 else "a real loss" if hi < 0 else "could be luck")
        say(f"  Gain from form: {100 * gain.mean() / none.mean():+.2f}% "
            f"(95% range {lo:+.2f}% to {hi:+.2f}%): {verdict}")

    # the same thing in plain numbers
    _, h0, pull0, _ = best[0.0]
    use = use.assign(level=level(use, h0, pull0))
    f10 = use[use["re10"] > 0].copy()
    f10["form"] = f10["ra10"] / f10["re10"]
    up = not lower_is_better  # for dismissals and runs conceded, a low figure is the good one
    lv = pd.qcut(f10["level"].rank(method="first", ascending=up), 3, labels=["weaker", "middle", "strong"])
    fm = pd.qcut(f10["form"].rank(method="first", ascending=up), 3, labels=["poor", "normal", "good"])
    g = f10.groupby([lv.rename("overall"), fm.rename("form")], observed=False)[["y", "exp"]].sum()
    cnt = f10.groupby([lv.rename("overall"), fm.rename("form")], observed=False).size()
    grid, cnt = (g["y"] / g["exp"]).unstack(), cnt.unstack()
    simple = f10.groupby(fm, observed=False)[["y", "exp"]].sum()
    simple = simple["y"] / simple["exp"]
    say(f"\n  What happened in the NEXT innings (100 = par {unit_word}; innings in brackets)")
    say(f"  {'Overall record':<18}{'poor form':>18}{'normal form':>18}{'good form':>18}")
    for r in ["strong", "middle", "weaker"]:
        say(f"  {r:<18}" + "".join(f"{100 * grid.loc[r, c]:>9.0f} ({cnt.loc[r, c]:>6,})" for c in ["poor", "normal", "good"]))
    say(f"  {'all players':<18}" + "".join(f"{100 * simple[c]:>9.0f} {'':>8}" for c in ["poor", "normal", "good"]))


def main():
    RESULTS.mkdir(exist_ok=True)
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    bat = pd.read_csv(TABLES / "batting.csv", parse_dates=["date"], dtype={"match_id": str, "player_id": str})
    bowl = pd.read_csv(TABLES / "bowling.csv", parse_dates=["date"], dtype={"match_id": str, "player_id": str})
    bat = bat.sort_values(["date", "match_id", "innings", "position"]).reset_index(drop=True)
    bowl = bowl.sort_values(["date", "match_id", "innings"]).reset_index(drop=True)
    say("RECENT FORM TEST")
    say(f"Matches from {bat['date'].min():%d %b %Y} to {bat['date'].max():%d %b %Y}: "
        f"{bat['match_id'].nunique():,} matches, {len(bat):,} batting innings, {len(bowl):,} bowling spells")
    say("Innings per competition: " + ", ".join(f"{k} {v:,}" for k, v in bat["league"].value_counts().items()))

    pos = position_group(bat["position"].values)
    a = bat.assign(y=bat["runs"], x=1.0)
    a["exp"] = add_par(a, pos)
    run_test(a, "BATTING: runs per innings", "runs", say)

    keep = bat["balls"] > 0
    b = bat[keep].reset_index(drop=True)
    b = b.assign(y=b["runs"], x=b["balls"].astype(float))
    b["exp"] = add_par(b, position_group(b["position"].values))
    run_test(b, "BATTING: scoring speed (strike rate)", "strike rate", say)

    c = bat[keep].reset_index(drop=True)
    c = c.assign(y=c["out"], x=c["balls"].astype(float))
    c["exp"] = add_par(c, position_group(c["position"].values))
    run_test(c, "BATTING: getting out (chance per ball, so LOWER than 100 is better)", "dismissals", say, lower_is_better=True)

    bowl = bowl[bowl["balls"] > 0].reset_index(drop=True)
    d = bowl.assign(y=bowl["wickets"], x=bowl["balls"].astype(float))
    d["exp"] = add_par(d, np.ones(len(d), int))
    run_test(d, "BOWLING: wickets per ball", "wickets", say)

    e = bowl.assign(y=bowl["conceded"], x=bowl["balls"].astype(float))
    e["exp"] = add_par(e, np.ones(len(e), int))
    run_test(e, "BOWLING: runs conceded per ball (so LOWER than 100 is better)", "runs conceded", say, lower_is_better=True)

    (RESULTS / "form_test.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {RESULTS / 'form_test.txt'}")


if __name__ == "__main__":
    main()
