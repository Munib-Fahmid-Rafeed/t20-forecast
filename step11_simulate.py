"""STEP 11: play a match thousands of times, ball by ball.

Every simulated ball uses the ball model from step 10. Bowlers get overs the way they
usually do (new ball, middle, death), nobody bowls more than four overs or two in a row,
and batters come in at their usual positions. Counting the results gives each team's
chance of winning and the likely score of every player.
"""
import numpy as np
import pandas as pd
import torch

from step10_ball_model import DEVICE, INPUTS, BallNet, player_inputs, state_inputs
from step6_player_model import MODELS

PLAYERS = 12                                      # XI, plus an Impact Player if listed
SEGMENT = np.array([0] * 3 + [1] * 3 + [2] * 5 + [3] * 5 + [4] * 4)  # parts of an innings
SEGMENT_OVERS = np.bincount(SEGMENT)
NAMES = ["bat", "bat_out", "vs_spin", "vs_pace", "out_vs_spin", "out_vs_pace", "bat_known", "home",
         "bowl", "bowl_out", "type_runs", "type_out", "bowl_known", "spin"]
MATCH = ["league_rate", "league_out", "ground_runs", "ground_out"]


def add_overs_profile(f, balls):
    """How many overs each player has bowled in each part of an innings, before each match."""
    b = balls[["match_id", "bowler_id", "innings", "over"]].drop_duplicates()
    b = b[b["over"] < 20]
    seg = pd.Series(SEGMENT[b["over"].values], index=b.index)
    counts = pd.crosstab([b["match_id"], b["bowler_id"]], seg).reindex(columns=range(5), fill_value=0)
    counts.columns = [f"seg{k}" for k in range(5)]
    f = f.merge(counts, how="left", left_on=["match_id", "player_id"], right_index=True)
    cols = list(counts.columns)
    f[cols] = f[cols].fillna(0)
    f = f.sort_values(["date", "match_id"], kind="stable")
    f[cols] = f.groupby("player_id")[cols].cumsum() - f[cols]
    return f


def load_model(name="ball_model.pt"):
    model = BallNet(np.zeros(len(INPUTS)), np.ones(len(INPUTS)))
    model.load_state_dict(torch.load(MODELS / name, map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


def line_up(f, sharp=2.0):
    """Arrange each match as [match, team, player]. Needs the columns of add_overs_profile."""
    p = player_inputs(f)
    f = f.reset_index(drop=True)
    p = p.reset_index(drop=True)
    seg = f[[f"seg{k}" for k in range(5)]].values
    base = SEGMENT_OVERS / 20
    share = (seg + 12 * base) / (seg.sum(1, keepdims=True) + 12) / SEGMENT_OVERS   # per over
    use = (f["balls_bowled"].values / 6)[:, None] * share[:, SEGMENT]              # [player, over]
    use = use ** sharp              # captains favour their main bowlers more than a plain average suggests
    order = f["position"].fillna(9).values + (1 - f["bat_chance"].values)
    matches, sides = [], []
    data = {n: [] for n in NAMES + MATCH + ["use", "there"]}
    for mid, idx in f.groupby("match_id", sort=False).indices.items():
        teams = list(dict.fromkeys(f["team"].values[idx]))
        if len(teams) != 2:
            continue
        rows = []
        for t in teams:
            k = idx[f["team"].values[idx] == t]
            if len(k) > PLAYERS:      # keep the players likeliest to bat or bowl
                worth = f["bat_chance"].values[k] * f["balls_faced"].values[k] + f["balls_bowled"].values[k]
                k = k[np.argsort(-worth)[:PLAYERS]]
            rows.append(k[np.argsort(order[k], kind="stable")])
        if min(len(r) for r in rows) < 11:
            continue
        pad = np.array([np.r_[r, [r[-1]] * (PLAYERS - len(r))] for r in rows]).astype(int)
        there = np.array([np.arange(PLAYERS) < len(r) for r in rows])
        for n in NAMES:
            data[n].append(p[n].values[pad])
        for n in MATCH:
            data[n].append(p[n].values[idx[0]])
        data["use"].append(use[pad] * there[..., None])
        data["there"].append(there)
        matches.append(mid)
        sides.append(([f["team"].values[r[0]] for r in rows], [f["player_id"].values[r] for r in rows]))
    return matches, sides, {k: torch.as_tensor(np.array(v), dtype=torch.float32, device=DEVICE) for k, v in data.items()}


@torch.no_grad()
def simulate(model, d, sims=2000, seed=0, bat_first=None, day_runs=0.05, day_out=0.04):
    """bat_first: 0 or 1 for the team that bats first, or None when the toss is unknown."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n_match = d["there"].shape[0]
    m = torch.arange(n_match, device=DEVICE).repeat_interleave(sims)
    n = len(m)
    r = torch.arange(n, device=DEVICE)
    zero = lambda *s: torch.zeros(s, device=DEVICE)
    first = (r % 2) if bat_first is None else torch.full((n,), int(bat_first), device=DEVICE)
    totals, bat_runs, bat_balls = zero(n, 2), zero(n, 2, PLAYERS), zero(n, 2, PLAYERS)
    batted, wkts, conceded, bowled = zero(n, 2, PLAYERS), zero(n, 2, PLAYERS), zero(n, 2, PLAYERS), zero(n, 2, PLAYERS)
    lost = zero(n, 2)
    # nobody knows exactly how the pitch plays on the day, so each simulation draws its own
    day_r, day_o = torch.randn(n, device=DEVICE, generator=g) * day_runs, torch.randn(n, device=DEVICE, generator=g) * day_out
    fixed = [d["league_rate"][m], d["league_out"][m], d["ground_runs"][m] + day_r, d["ground_out"][m] + day_o]
    par = torch.exp(fixed[0])
    target = zero(n)

    for innings in (0, 1):
        t = first if innings == 0 else 1 - first
        o = 1 - t
        ball, wk, runs = zero(n), zero(n), zero(n)
        on, off, nxt = torch.zeros(n, dtype=torch.long, device=DEVICE), torch.ones(n, dtype=torch.long, device=DEVICE), 2 * torch.ones(n, dtype=torch.long, device=DEVICE)
        size = d["there"][m, t].sum(1).long()
        batted[r, t, 0] = batted[r, t, 1] = 1
        w0 = d["use"][m, o, :, 0] + 1e-5 * d["there"][m, o]
        bowler = torch.multinomial(w0, 1, generator=g).squeeze(1)
        live = torch.ones(n, dtype=torch.bool, device=DEVICE)
        second = torch.full((n,), float(innings), device=DEVICE)
        for _ in range(170):
            v = lambda name, team, who: d[name][m, team, who]
            s = v("spin", o, bowler)
            bat = v("bat", t, on) + s * v("vs_spin", t, on) + (1 - s) * v("vs_pace", t, on)
            bo = v("bat_out", t, on) + s * v("out_vs_spin", t, on) + (1 - s) * v("out_vs_pace", t, on)
            pair = fixed + [v("type_runs", o, bowler), v("type_out", o, bowler), bat, bo, v("bowl", o, bowler),
                            v("bowl_out", o, bowler), s, v("bat_known", t, on), v("bowl_known", o, bowler),
                            v("home", t, on), v("home", o, bowler)]
            state = state_inputs(ball.clamp(max=119), wk.clamp(max=9), bat_balls[r, t, on], bat_runs[r, t, on], runs,
                                 (on + 1).float().clamp(max=11), second, target, par, bowled[r, o, bowler])
            y = torch.multinomial(torch.softmax(model(torch.stack(pair + state, 1)), 1), 1, generator=g).squeeze(1)
            u = torch.rand(n, device=DEVICE, generator=g)
            wide, nb, bye = y == 8, y == 9, y == 10
            hit = torch.tensor([0, 1, 2, 3, 4, 6, 0, 0, 0, 0, 0.0], device=DEVICE)[y]
            hit = torch.where(nb, torch.where(u < .48, 0., torch.where(u < .74, 1., torch.where(u < .80, 2., torch.where(u < .92, 4., 6.)))), hit)
            extra = torch.where(wide, torch.where(u < .91, 1., torch.where(u < .965, 2., 5.)),
                                torch.where(nb, 1., torch.where(bye, torch.where(u < .83, 1., torch.where(u < .90, 2., 4.)), 0.)))
            a = live.float()
            legal = (~wide & ~nb).float() * a
            runs = runs + (hit + extra) * a
            bat_runs[r, t, on] += hit * a
            bat_balls[r, t, on] += (~wide).float() * a
            conceded[r, o, bowler] += (hit + torch.where(wide | nb, extra, 0.)) * a
            bowled[r, o, bowler] += legal
            wkts[r, o, bowler] += (y == 6).float() * a
            ball = ball + legal
            # wickets: the new man takes the strike, or the other end after half of the run outs
            gone = ((y == 6) | (y == 7)) & live
            other = gone & (y == 7) & (u < 0.5)
            wk = wk + gone.float()
            all_out = (wk >= 10) | (gone & (nxt >= size))
            come = gone & ~all_out
            on = torch.where(come & ~other, nxt, on)
            off = torch.where(come & other, nxt, off)
            batted[r[come], t[come], nxt[come]] = 1
            nxt = nxt + come.long()
            # odd runs change the ends, and so does the end of an over
            odd = ((hit + torch.where(bye, extra, 0.)) % 2 == 1) & live
            end = (legal > 0) & (ball % 6 == 0)
            swap = odd ^ end
            on, off = torch.where(swap, off, on), torch.where(swap, on, off)
            live = live & (ball < 120) & ~all_out
            if innings == 1:
                live = live & (runs < target)
            if not live.any():
                break
            if end.any():
                w = d["use"][m, o].gather(2, (ball / 6).long().clamp(max=19)[:, None, None].expand(-1, PLAYERS, 1)).squeeze(2)
                w = (w + 1e-5) * d["there"][m, o] * (bowled[r, o] < 23.5)
                w = w.scatter(1, bowler[:, None], 0.0)
                w = torch.where(w.sum(1, keepdim=True) > 0, w, d["there"][m, o])
                bowler = torch.where(end, torch.multinomial(w, 1, generator=g).squeeze(1), bowler)
        totals[r, t] = runs
        lost[r, t] = wk
        target = runs + 1
    a, b = totals[:, 0], totals[:, 1]
    win = (a > b).float() + 0.5 * (a == b).float()     # a tie goes to a super over: 50-50
    shape = lambda z: z.view(n_match, sims, *z.shape[1:])
    return dict(win=shape(win), totals=shape(totals), lost=shape(lost), runs=shape(bat_runs), batted=shape(batted),
                wickets=shape(wkts), conceded=shape(conceded), bowled=shape(bowled), first=shape(first))
