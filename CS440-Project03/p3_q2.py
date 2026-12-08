"""
Question 2 - Given a state (map / probabilities / location), predict the number of moves
our (improved) bot still needs to find the LostBot.   + Bonus question.
"""
import numpy as np, json, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3_common as C
from p3_ml import Standardizer, RidgeRegression, MLP, r2, bootstrap_ci

d = np.load("results/data.npz")
out = {}
ships = {si: C.Ship(seed=1000 + si) for si in range(40)}

m = d["bot"] == 1                                    # our bot only
grids, locs, sid = d["grids"][m], d["locs"][m], d["ship"][m]
y = d["remaining"][m].astype(float)
step = d["step"][m]
F11 = d["feats"][m]

# ---- extra bot-centred feature block: probability mass in BFS-distance rings around the bot
RING_EDGES = np.arange(0, 66, 3)                     # 0-2, 3-5, ..., 63-65
def ring_features(ship, p, loc):
    dd = ship.dist[loc]
    idx = np.clip(np.digitize(dd, RING_EDGES) - 1, 0, len(RING_EDGES) - 1)
    return np.bincount(idx, weights=p, minlength=len(RING_EDGES))

def full_features(ship, p, loc):
    return np.concatenate([C.state_features(ship, p, loc), ring_features(ship, p, loc)])

def vec_from_grid(ship, g):
    return g[ship.cells[:, 0], ship.cells[:, 1]].astype(float)

FULL = np.array([
    full_features(ships[s], vec_from_grid(ships[s], g), int(ships[s].index[r, c]))
    for s, g, (r, c) in zip(sid, grids, locs)
])
names_full = C.FEATURE_NAMES + [f"ring_{a}-{a+2}" for a in RING_EDGES]

# ---- split BY SHIP so test layouts were never seen in training
tr = sid < 25; va = (sid >= 25) & (sid < 30); te = sid >= 30
out["n_states"] = {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}
out["target_stats"] = {"mean": float(y.mean()), "std": float(y.std()), "median": float(np.median(y))}

def metrics(yt, yp):
    return {"MSE": float(np.mean((yt - yp) ** 2)), "MAE": float(np.mean(np.abs(yt - yp))), "R2": float(r2(yt, yp))}

res, preds = {}, {}
# (0) "random guess" baselines
mu = y[tr].mean()
preds["mean"] = np.full(te.sum(), mu)
res["predict train mean"] = metrics(y[te], preds["mean"])
rng = np.random.default_rng(0)
res["random guess (shuffled train targets)"] = metrics(y[te], rng.choice(y[tr], te.sum()))

# (1) linear regression on the 11 summary features
sd11 = Standardizer().fit(F11[tr])
lin11 = RidgeRegression(1.0).fit(sd11.transform(F11[tr]), y[tr])
preds["lin11"] = lin11.predict(sd11.transform(F11[te]))
res["linear, 11 features"] = metrics(y[te], preds["lin11"])

# (2) linear regression on 11 features + distance rings
sdF = Standardizer().fit(FULL[tr])
Xtr, Xva, Xte = sdF.transform(FULL[tr]), sdF.transform(FULL[va]), sdF.transform(FULL[te])
linF = RidgeRegression(1.0).fit(Xtr, y[tr])
preds["linF"] = linF.predict(Xte)
res["linear, 11 + ring features"] = metrics(y[te], preds["linF"])
out["linear_weights"] = {n: float(w) for n, w in zip(names_full, linF.w[:-1])}

# (3) neural network (own MLP)
SCALE = 100.0
mlp = MLP([Xtr.shape[1], 64, 32, 1], lr=1e-3, l2=1e-4, seed=0)
mlp.fit(Xtr, y[tr] / SCALE, Xva, y[va] / SCALE, epochs=80, batch=256, patience=12)
preds["mlp"] = mlp.predict(Xte) * SCALE
res["MLP 64-32, 11 + ring features"] = metrics(y[te], preds["mlp"])
res["MLP train"] = metrics(y[tr], mlp.predict(Xtr) * SCALE)
out["results_test_ships"] = res
pickle.dump({"mlp": mlp, "sd": sdF, "ring_edges": RING_EDGES}, open("results/q2_model.pkl", "wb"))

# ---- Monte-Carlo check: how well do we predict the TRUE expected remaining moves?
# For a sample of test states, estimate E[remaining | state] by rolling out the bot many times
# with the LostBot drawn from the current belief. This removes the luck in single outcomes.
rng = np.random.default_rng(7)
te_idx = np.flatnonzero(te)
pick = rng.choice(te_idx, 150, replace=False)
mc_mean, mc_var = [], []
for i in pick:
    s = ships[sid[i]]
    p = vec_from_grid(s, grids[i]); p /= p.sum()
    loc = int(s.index[locs[i][0], locs[i][1]])
    r = C.rollout_from_state(s, "improved", p, loc, rng, n_rollouts=60)
    mc_mean.append(r.mean()); mc_var.append(r.var())
mc_mean, mc_var = np.array(mc_mean), np.array(mc_var)
pos = np.searchsorted(te_idx, pick)
mc = {}
for k in ("mean", "lin11", "linF", "mlp"):
    mc[k] = metrics(mc_mean, preds[k][pos])
mc["single-outcome noise (avg variance of one episode around its expectation)"] = float(mc_var.mean())
mc["observed single outcome vs MC mean"] = metrics(mc_mean, y[pick])
out["monte_carlo_check_150_states"] = mc

# ---- figures
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
sub = rng.choice(te.sum(), 4000, replace=False)
ax[0].scatter(y[te][sub], preds["mlp"][sub], s=4, alpha=.3)
mx = np.percentile(y[te], 99)
ax[0].plot([0, mx], [0, mx], "k--"); ax[0].set_xlim(0, mx); ax[0].set_ylim(0, mx)
ax[0].set_xlabel("actual remaining moves (one episode)"); ax[0].set_ylabel("MLP prediction")
ax[0].set_title(f"Test ships: R² = {res['MLP 64-32, 11 + ring features']['R2']:.2f} vs single outcomes")
ax[1].scatter(mc_mean, preds["mlp"][pos], s=14, label="MLP")
ax[1].scatter(mc_mean, preds["linF"][pos], s=10, alpha=.6, label="linear")
mx2 = mc_mean.max() * 1.05
ax[1].plot([0, mx2], [0, mx2], "k--"); ax[1].legend()
ax[1].set_xlabel("Monte-Carlo E[remaining moves] (60 rollouts)"); ax[1].set_ylabel("prediction")
ax[1].set_title(f"vs expected value: MLP R² = {mc['mlp']['R2']:.2f}")
ax[2].plot(np.array(mlp.train_curve) * SCALE ** 2, label="train")
ax[2].plot(np.array(mlp.val_curve) * SCALE ** 2, label="validation (unseen ships)")
ax[2].set_xlabel("epoch"); ax[2].set_ylabel("MSE (moves²)"); ax[2].legend(); ax[2].set_title("MLP learning curve")
plt.tight_layout(); plt.savefig("results/q2_predictions.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
labels = ["predict mean", "linear (11)", "linear (11+rings)", "MLP"]
keys = ["predict train mean", "linear, 11 features", "linear, 11 + ring features", "MLP 64-32, 11 + ring features"]
ax[0].bar(labels, [res[k]["MAE"] for k in keys], color=["gray", "tab:green", "tab:olive", "tab:blue"])
ax[0].set_ylabel("MAE on unseen ships (moves)"); ax[0].set_title("Single-episode targets")
ax[1].bar(labels, [mc[k]["MAE"] for k in ("mean", "lin11", "linF", "mlp")], color=["gray", "tab:green", "tab:olive", "tab:blue"])
ax[1].set_ylabel("MAE vs Monte-Carlo expectation (moves)"); ax[1].set_title("Expected-value targets (150 test states)")
plt.tight_layout(); plt.savefig("results/q2_model_comparison.png", dpi=130); plt.close()

# error by step
fig, ax = plt.subplots(figsize=(7, 4))
ks = range(0, 40, 2)
ax.plot(ks, [np.mean(np.abs(y[te][step[te] == k] - preds["mlp"][step[te] == k])) for k in ks], "o-", label="MLP")
ax.plot(ks, [np.mean(np.abs(y[te][step[te] == k] - mu)) for k in ks], "o-", c="gray", label="predict mean")
ax.set_xlabel("step in episode"); ax.set_ylabel("MAE (moves)"); ax.legend(); ax.set_title("Prediction error over the episode")
plt.tight_layout(); plt.savefig("results/q2_error_by_step.png", dpi=130); plt.close()

json.dump(out, open("results/q2_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
