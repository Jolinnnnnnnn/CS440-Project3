"""
Bonus - does the learned 'remaining moves' model ever suggest a better action than our bot's?

For a state (p, loc) and a candidate target t, one-step lookahead with the learned model f:
  Q(t) = dist(loc, t) + P(found at t) * 0
                      + P(ping at t)    * f(state after PING at t)
                      + P(no ping at t) * f(state after NO PING at t)
Model's action = argmin_t Q(t).  If it differs from the bot's action we VERIFY with Monte-Carlo
rollouts (common random numbers): go to the model's target first, then follow the bot,
versus the bot's own target, then follow the bot.
"""
import numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3_common as C
from p3_ml import Standardizer, RidgeRegression, bootstrap_ci

d = np.load("results/data.npz")
ships = {si: C.Ship(seed=1000 + si) for si in range(40)}
RING_EDGES = np.arange(0, 66, 3)

def ring_features(ship, p, loc):
    idx = np.clip(np.digitize(ship.dist[loc], RING_EDGES) - 1, 0, len(RING_EDGES) - 1)
    return np.bincount(idx, weights=p, minlength=len(RING_EDGES))

def full_features(ship, p, loc):
    return np.concatenate([C.state_features(ship, p, loc), ring_features(ship, p, loc)])

def vec(ship, g):
    return g[ship.cells[:, 0], ship.cells[:, 1]].astype(float)

# ---- refit the (best) linear model on training ships, as in Q2
m = d["bot"] == 1
sid, grids, locs, y = d["ship"][m], d["grids"][m], d["locs"][m], d["remaining"][m].astype(float)
tr = sid < 30
FULL_tr = np.array([full_features(ships[s], vec(ships[s], g), int(ships[s].index[r, c]))
                    for s, g, (r, c) in zip(sid[tr], grids[tr], locs[tr])])
sd = Standardizer().fit(FULL_tr)
model = RidgeRegression(1.0).fit(sd.transform(FULL_tr), y[tr])
f = lambda ship, p, loc: float(model.predict(sd.transform(full_features(ship, p, loc)[None]))[0])

def lookahead_choice(ship, p, loc, n_cand=15):
    score = p / (ship.dist[loc] + 0.5); score[loc] = -1
    cand = set(np.argsort(score)[::-1][:n_cand]) | set(np.argsort(p)[::-1][:5])
    cand.discard(loc)
    best, bestQ, Qs = None, np.inf, {}
    for t in cand:
        t = int(t)
        pp = C.p_ping(ship, t); pp[t] = 0
        p_found = p[t]
        p_ping_ = float((p * pp).sum())
        p_noping = 1 - p_found - p_ping_
        Q = float(ship.dist[loc, t])
        if p_ping_ > 1e-9:
            Q += p_ping_ * max(f(ship, C.bayes_update(ship, p, t, "PING"), t), 0)
        if p_noping > 1e-9:
            Q += p_noping * max(f(ship, C.bayes_update(ship, p, t, "NO PING"), t), 0)
        Qs[t] = Q
        if Q < bestQ:
            best, bestQ = t, Q
    return best, Qs

def rollout_first(ship, p, loc, first, seeds, losts):
    """Go to `first`, then follow our bot. Common random numbers via fixed seeds/losts."""
    out = []
    for sd_, lost in zip(seeds, losts):
        rng = np.random.default_rng(sd_)
        r = C.run_episode(ship, "improved", first, lost, rng, p0=p, record=False)
        out.append(ship.dist[loc, first] + r["moves"])
    return np.array(out)

rng = np.random.default_rng(11)
te_idx = np.flatnonzero(sid >= 30)
pick = rng.choice(te_idx, 300, replace=False)
n_diff, gains, rows = 0, [], []
for i in pick:
    s = ships[sid[i]]
    p = vec(s, grids[i]); p /= p.sum()
    loc = int(s.index[locs[i][0], locs[i][1]])
    bot_t = C.target_improved(s, p, loc)
    mod_t, Qs = lookahead_choice(s, p, loc)
    if mod_t == bot_t:
        continue
    n_diff += 1
    losts = rng.choice(s.n, 80, p=p)
    seeds = rng.integers(1 << 30, size=80)
    r_bot = rollout_first(s, p, loc, bot_t, seeds, losts)
    r_mod = rollout_first(s, p, loc, mod_t, seeds, losts)
    gains.append(r_bot.mean() - r_mod.mean())       # > 0  => model's action is better
    rows.append({"state": int(i), "bot_target_dist": int(s.dist[loc, bot_t]),
                 "model_target_dist": int(s.dist[loc, mod_t]),
                 "bot_mc": float(r_bot.mean()), "model_mc": float(r_mod.mean()),
                 "Q_bot": float(Qs.get(bot_t, np.nan)), "Q_model": float(Qs[mod_t])})

gains = np.array(gains)
out = {
    "states_checked": len(pick),
    "model_disagrees_with_bot": n_diff,
    "frac_disagree": n_diff / len(pick),
    "mean_gain_moves_when_disagree(+ = model better)": float(gains.mean()) if len(gains) else None,
    "gain_ci95": bootstrap_ci(gains) if len(gains) > 2 else None,
    "frac_model_better": float((gains > 0).mean()) if len(gains) else None,
    "avg_bot_target_dist": float(np.mean([r["bot_target_dist"] for r in rows])) if rows else None,
    "avg_model_target_dist": float(np.mean([r["model_target_dist"] for r in rows])) if rows else None,
}
json.dump({"summary": out, "rows": rows}, open("results/bonus_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))

if len(gains):
    plt.figure(figsize=(6, 4))
    plt.hist(gains, bins=30)
    plt.axvline(0, c="k", ls="--")
    plt.xlabel("MC remaining moves: bot's action − model's action  (>0 = model better)")
    plt.ylabel("# states"); plt.title("Bonus: verifying the model's suggested actions")
    plt.tight_layout(); plt.savefig("results/bonus_gains.png", dpi=130)
