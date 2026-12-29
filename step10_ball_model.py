"""STEP 10: learn what happens on each ball (PyTorch, uses the GPU if there is one).

For every ball the model knows who is batting and bowling (their ratings BEFORE that
match), pace or spin, the ground, the league and the state of the match. It gives the
chance of each outcome: 0, 1, 2, 3, 4, 6, a wicket, a run out, a wide and so on.
"""
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import step5_ratings
from step2_build import TABLES
from step3_form_test import RESULTS
from step6_player_model import MODELS, TEST_FROM, with_bat_first

OUTCOMES = ["0", "1", "2", "3", "4", "6", "wicket", "run out", "wide", "no-ball", "bye"]
INPUTS = ["league_rate", "league_out", "ground_runs", "ground_out", "type_runs", "type_out",
          "bat", "bat_out", "bowl", "bowl_out", "spin", "bat_known", "bowl_known", "home_bat", "home_bowl",
          "over", "ball_in_over", "powerplay", "death", "wickets", "faced", "bat_runs_pace", "score_rate", "position",
          "second", "need_rate", "need_gap", "balls_left", "bowler_balls"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def player_inputs(f):
    """What the ball model needs to know about each player before the match."""
    log = lambda s: np.log(s.astype(float).clip(lower=0.05))
    return pd.DataFrame({
        "match_id": f["match_id"], "player_id": f["player_id"],
        "league_rate": log(f["league_rate"]), "league_out": log(f["league_out"]),
        "ground_runs": log(f["ground_runs"]), "ground_out": log(f["ground_out"]),
        "bat": log(f["bat_rating"]), "bat_out": log(f["bat_out_rating"]),
        "vs_spin": log(f["vs_spin"]), "vs_pace": log(f["vs_pace"]),
        "out_vs_spin": log(f["out_vs_spin"]), "out_vs_pace": log(f["out_vs_pace"]),
        "bat_known": np.log1p(f["bat_evidence"]) / 5, "home": f["home"].clip(upper=0.6),
        "bowl": log(f["bowl_rating"]), "bowl_out": log(f["bowl_out_rating"]),
        "type_runs": log(f["ground_helps"]), "type_out": log(f["ground_helps_out"]),
        "bowl_known": np.log1p(f["bowl_evidence"]) / 5,
        # rounded, so that "looked up" and "worked out" types look the same to the model
        "spin": np.where(f["is_spin"] > 0.85, 1.0, np.where(f["is_spin"] < 0.15, 0.0, 0.5)),
    })


def state_inputs(ball, wickets, faced, bat_runs, runs, position, second, target, par_rate, bowler_balls):
    """The match situation, written the same way for training and for simulation."""
    lib = torch if torch.is_tensor(ball) else np
    clip = (lambda x, a, b: torch.clamp(x, a, b)) if lib is torch else np.clip
    left = clip(120.0 - ball, 1, 120)
    need = clip((target - runs) / left * 6, 0, 36) * second
    par = par_rate * 6
    over = lib.floor(ball / 6)
    return [over / 20, (ball - over * 6) / 6, (over < 6) * 1.0, (over >= 16) * 1.0, wickets / 10,
            lib.log1p(faced) / 4, clip(bat_runs / clip(faced, 1, 999), 0, 4) * (faced > 5),
            clip(runs / clip(ball, 6, 999) / par_rate, 0, 3), position / 11,
            second, need / 12, clip((need - par) / 6, -2, 3) * second, second * left / 120, bowler_balls / 24]


def make_training_table(f, balls, matches):
    b = balls.reset_index(drop=True)
    kind = b["wicket"].values
    bowler_out = np.isin(kind, ["bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"])
    other_out = (kind != "") & ~bowler_out & ~np.isin(kind, ["retired hurt", "retired not out", "retired out"])
    r = b["batter_runs"].values
    y = np.select([bowler_out, other_out, b["wides"] > 0, b["noballs"] > 0, (b["byes"] + b["legbyes"]) > 0,
                   r == 0, r == 1, r == 2, r == 3, r >= 6], [6, 7, 8, 9, 10, 0, 1, 2, 3, 5], 4)
    legal = ((b["wides"] == 0) & (b["noballs"] == 0)).astype(int)
    out = (bowler_out | other_out).astype(int)
    inn = b["match_id"] + "_" + b["innings"].astype(str)
    before = lambda s, key: s.groupby(key, sort=False).cumsum() - s
    b["legal"], b["y"] = legal, y
    ball = before(legal, inn).clip(upper=119)
    wickets = before(pd.Series(out), inn).clip(upper=9)
    runs = before(b["total"], inn)
    bat_key, bowl_key = inn + b["batter_id"], inn + b["bowler_id"]
    faced = before((b["wides"] == 0).astype(int), bat_key)
    bat_runs = before(b["batter_runs"], bat_key)
    bowler_balls = before(legal, bowl_key)
    new_man = ~bat_key.duplicated()
    position = new_man.groupby(inn, sort=False).cumsum().groupby(bat_key, sort=False).transform("first").clip(upper=11)
    first_total = b[b["innings"] == 1].groupby("match_id")["total"].sum()
    target = b["match_id"].map(first_total).fillna(0) + 1

    p = player_inputs(f).drop_duplicates(["match_id", "player_id"])
    keys = pd.MultiIndex.from_frame(p[["match_id", "player_id"]])
    where = pd.Series(np.arange(len(p)), index=keys)
    i = where.reindex(pd.MultiIndex.from_arrays([b["match_id"], b["batter_id"]])).values
    j = where.reindex(pd.MultiIndex.from_arrays([b["match_id"], b["bowler_id"]])).values
    ok = ~np.isnan(i) & ~np.isnan(j) & (b["innings"].values <= 2)
    i, j = np.nan_to_num(i).astype(int), np.nan_to_num(j).astype(int)
    v = {c: p[c].values for c in p.columns[2:]}
    second = (b["innings"].values == 2).astype(float)
    par_rate = np.exp(v["league_rate"][i])
    state = state_inputs(ball.values.astype(float), wickets.values.astype(float), faced.values.astype(float),
                         bat_runs.values.astype(float), runs.values.astype(float), position.values.astype(float), second,
                         target.values.astype(float), par_rate, bowler_balls.values.astype(float))
    x = np.column_stack(pair_inputs(v, i, j) + state).astype(np.float32)
    date = b["match_id"].map(matches.set_index("match_id")["date"]).values
    return x[ok], y[ok].astype(np.int64), date[ok], b.loc[ok, "match_id"].values


def pair_inputs(v, i, j):
    s = v["spin"][j]
    return [v["league_rate"][i], v["league_out"][i], v["ground_runs"][i], v["ground_out"][i], v["type_runs"][j], v["type_out"][j],
            v["bat"][i] + s * v["vs_spin"][i] + (1 - s) * v["vs_pace"][i],
            v["bat_out"][i] + s * v["out_vs_spin"][i] + (1 - s) * v["out_vs_pace"][i],
            v["bowl"][j], v["bowl_out"][j], s, v["bat_known"][i], v["bowl_known"][j], v["home"][i], v["home"][j]]


class BallNet(nn.Module):
    def __init__(self, mean, std, width=160):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(len(INPUTS), width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, len(OUTCOMES)))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def train(x, y, epochs=8, seed=0, say=print):
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    model = BallNet(mean, std).to(DEVICE)
    xt, yt = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    size = 8192
    steps = epochs * (len(x) // size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    for epoch in range(epochs):
        order, total = torch.randperm(len(x), device=DEVICE), 0.0
        for k in range(len(x) // size):
            pick = order[k * size:(k + 1) * size]
            loss = nn.functional.cross_entropy(model(xt[pick]), yt[pick])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            total += loss.detach()
        say(f"    round {epoch + 1} of {epochs}: error {float(total) / (len(x) // size):.4f}")
    return model.eval()


def predict(model, x):
    with torch.no_grad():
        return torch.cat([torch.softmax(model(torch.from_numpy(x[k:k + 200000]).to(DEVICE)), 1).cpu()
                          for k in range(0, len(x), 200000)]).numpy()


def prepare():
    tables = step5_ratings.load_tables()
    f = with_bat_first(step5_ratings.build_features(tables))
    balls = pd.read_csv(TABLES / "balls.csv.gz", keep_default_na=False,
                        dtype={"match_id": str, "batter_id": str, "bowler_id": str, "wicket": str})
    return tables, f, balls


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    start = time.time()
    print(f"  using: {'GPU ' + torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'processor (no GPU found)'}")
    print("  preparing two million balls ...", flush=True)
    tables, f, balls = prepare()
    x, y, date, _ = make_training_table(f, balls, tables[0])
    recent = date >= np.datetime64("2008-01-01")
    old, new = recent & (date < np.datetime64(TEST_FROM)), date >= np.datetime64(TEST_FROM)
    print(f"  learning from {old.sum():,} older balls ...", flush=True)
    model = train(x[old], y[old])
    torch.save(model.state_dict(), MODELS / "ball_model_test.pt")
    p, t = predict(model, x[new]), y[new]
    base = np.bincount(y[old], minlength=len(OUTCOMES)) / old.sum()
    err = lambda q: -np.log(np.maximum(q[np.arange(len(t)), t] if q.ndim == 2 else q[t], 1e-9)).mean()
    lines = ["BALL MODEL", f"Checked on {new.sum():,} balls from {TEST_FROM:%d %b %Y}, which it had not seen.",
             f"  error, same guess for every ball : {err(base):.4f}", f"  error, ball model                : {err(p):.4f}",
             "", f"  {'Outcome':<10}{'we said':>9}{'it was':>9}"]
    lines += [f"  {n:<10}{p[:, k].mean():>9.1%}{(t == k).mean():>9.1%}" for k, n in enumerate(OUTCOMES)]
    text = "\n".join(lines)
    print("\n" + text)
    (RESULTS / "ball_model.txt").write_text(text, encoding="utf-8")
    print("\n  final training on every ball ...", flush=True)
    torch.save(train(x[recent], y[recent]).state_dict(), MODELS / "ball_model.pt")
    print(f"  done in {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
