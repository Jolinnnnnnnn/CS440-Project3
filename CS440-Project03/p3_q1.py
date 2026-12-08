"""
Question 1 - Is there a meaningful difference between episodes/states of the two bots?
"""
import numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3_common as C
from p3_ml import PCA, kmeans, LogisticRegression, Standardizer, bootstrap_ci

d = np.load("results/data.npz")
out = {}
ep = d["episodes"]                    # ship, eid, bot, moves, detections, cost
B = {0: "Baseline (professor's bot)", 1: "Improved (our bot)"}
COL = {0: "tab:orange", 1: "tab:blue"}

# ------------------------------------------------------------------ 1a. episode level
for b in (0, 1):
    e = ep[ep[:, 2] == b]
    out[f"episodes_{b}"] = {k: [float(e[:, i].mean()), float(np.median(e[:, i]))]
                            for k, i in (("moves", 3), ("detections", 4), ("cost", 5))}
base, imp = ep[ep[:, 2] == 0], ep[ep[:, 2] == 1]
diff = base[:, 3] - imp[:, 3]                     # paired: same ship, start, LostBot
out["paired_moves_diff_mean"] = float(diff.mean())
out["paired_moves_diff_ci"] = bootstrap_ci(diff)
out["frac_improved_shorter"] = float((imp[:, 3] < base[:, 3]).mean())
out["frac_tie"] = float((imp[:, 3] == base[:, 3]).mean())
out["n_episodes_per_bot"] = int(len(base))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
bins = np.linspace(0, np.percentile(base[:, 3], 98), 40)
for b, e in ((0, base), (1, imp)):
    ax[0].hist(e[:, 3], bins=bins, alpha=.6, color=COL[b], label=B[b])
ax[0].set_xlabel("total moves in episode"); ax[0].set_ylabel("# episodes"); ax[0].legend()
ax[0].set_title("Episode length distribution")
ax[1].boxplot([base[:, 4], imp[:, 4]], tick_labels=["Baseline", "Improved"])
ax[1].set_ylabel("# detector uses"); ax[1].set_title("Detections per episode")
ax[2].scatter(base[:, 3], imp[:, 3], s=6, alpha=.4)
m = max(base[:, 3].max(), imp[:, 3].max())
ax[2].plot([0, m], [0, m], "k--", lw=1)
ax[2].set_xlabel("baseline moves"); ax[2].set_ylabel("improved moves")
ax[2].set_title("Paired episodes (same ship/start/LostBot)")
plt.tight_layout(); plt.savefig("results/q1_episode_lengths.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 1b. example states
rng = np.random.default_rng(3)
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
e0 = int(ep[ep[:, 2] == 0][5, 1]); e1 = int(ep[ep[:, 2] == 1][5, 1])
for row, eid in enumerate((e0, e1)):
    idx = np.flatnonzero(d["episode"] == eid)
    picks = idx[np.linspace(0, len(idx) - 1, 4).astype(int)]
    for j, i in enumerate(picks):
        g = d["grids"][i]
        ax[row, j].imshow(np.log10(g + 1e-6), cmap="magma", vmin=-6, vmax=0)
        r, c = d["locs"][i]
        ax[row, j].scatter(c, r, c="cyan", s=40, marker="*")
        ax[row, j].set_title(f"{['Baseline','Improved'][row]}  step {d['step'][i]}")
        ax[row, j].axis("off")
plt.suptitle("Example states: log10 P(LostBot in cell), star = LocatorBot (same ship, start, LostBot)")
plt.tight_layout(); plt.savefig("results/q1_example_states.png", dpi=120); plt.close()

# ------------------------------------------------------------------ 1c. features of states
F, y, ship = d["feats"], d["bot"], d["ship"]
names = C.FEATURE_NAMES
smd = {}
for j, n in enumerate(names):
    a, b = F[y == 0, j], F[y == 1, j]
    smd[n] = float((b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2))  # standardized mean diff
out["feature_means"] = {n: [float(F[y == 0, j].mean()), float(F[y == 1, j].mean())] for j, n in enumerate(names)}
out["feature_smd_improved_minus_baseline"] = smd

fig, ax = plt.subplots(2, 6, figsize=(20, 6.5))
for j, n in enumerate(names):
    a = ax.flat[j]
    lo, hi = np.percentile(F[:, j], [1, 99])
    bb = np.linspace(lo, hi, 40)
    for b in (0, 1):
        a.hist(F[y == b, j], bins=bb, alpha=.55, density=True, color=COL[b])
    a.set_title(f"{n}\nSMD={smd[n]:+.2f}", fontsize=9)
ax.flat[0].legend(["Baseline", "Improved"], fontsize=8)
plt.tight_layout(); plt.savefig("results/q1_feature_distributions.png", dpi=120); plt.close()

# ------------------------------------------------------------------ 1d. PCA of raw maps
X = d["grids"].reshape(len(y), -1).astype(np.float64)
# bot-location channel (one-hot) appended so the representation = map/probabilities + location
loc1h = np.zeros((len(y), 900)); loc1h[np.arange(len(y)), d["locs"][:, 0] * 30 + d["locs"][:, 1]] = 1
train = ship < 30
test = ~train
sub = np.random.default_rng(0).choice(np.flatnonzero(train), 15000, replace=False)
pca_raw = PCA().fit(np.hstack([X, loc1h])[sub], 50)
Zr = pca_raw.transform(np.hstack([X, loc1h]))
out["pca_raw_var_explained_2"] = float(pca_raw.explained_ratio[:2].sum())
out["pca_raw_var_explained_50"] = float(pca_raw.explained_ratio[:50].sum())

st = Standardizer().fit(F[train])
Fs = st.transform(F)
pca_f = PCA().fit(Fs[train], 2)
Zf = pca_f.transform(Fs)
out["pca_feat_var_explained_2"] = float(pca_f.explained_ratio[:2].sum())

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
s = np.random.default_rng(1).choice(len(y), 6000, replace=False)
for b in (0, 1):
    m_ = s[y[s] == b]
    ax[0].scatter(Zr[m_, 0], Zr[m_, 1], s=3, alpha=.35, c=COL[b], label=B[b])
    ax[1].scatter(Zf[m_, 0], Zf[m_, 1], s=3, alpha=.35, c=COL[b], label=B[b])
ax[0].set_title(f"PCA of raw states (map + location, 1800-d)\nPC1+PC2 = {100*out['pca_raw_var_explained_2']:.1f}% var")
ax[1].set_title(f"PCA of 11 bot-centred features\nPC1+PC2 = {100*out['pca_feat_var_explained_2']:.1f}% var")
ax[0].legend(markerscale=4); ax[1].legend(markerscale=4)
ax[2].plot(np.cumsum(pca_raw.explained_ratio[:50]), "o-", ms=3)
ax[2].set_xlabel("# components"); ax[2].set_ylabel("cumulative explained variance")
ax[2].set_title("Raw-state PCA spectrum")
plt.tight_layout(); plt.savefig("results/q1_pca.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 1e. k-means (unsupervised)
km_res = {}
sub2 = np.random.default_rng(2).choice(len(y), 8000, replace=False)
for k in (2, 4, 8):
    lab, _, _ = kmeans(Fs[sub2], k, seed=0)
    purity = sum(max((y[sub2][lab == j] == 0).sum(), (y[sub2][lab == j] == 1).sum()) for j in range(k)) / len(sub2)
    frac_imp = [float((y[sub2][lab == j] == 1).mean()) for j in range(k)]
    km_res[k] = {"purity": float(purity), "frac_improved_per_cluster": frac_imp}
out["kmeans"] = km_res

# ------------------------------------------------------------------ 1f. can a classifier tell the bots apart?
def fit_eval(Xtr, ytr, Xte, yte, lr=0.2, n_iter=3000):
    sd = Standardizer().fit(Xtr)
    clf = LogisticRegression(lr=lr, n_iter=n_iter).fit(sd.transform(Xtr), ytr)
    return clf, sd, float((clf.predict(sd.transform(Xte)) == yte).mean()), float((clf.predict(sd.transform(Xtr)) == ytr).mean())

clf_res = {}
clf_f, sd_f, acc_f, tr_f = fit_eval(F[train], y[train], F[test], y[test])
clf_res["features(11)"] = {"train": tr_f, "test": acc_f}
_, _, acc_r, tr_r = fit_eval(Zr[train], y[train], Zr[test], y[test])
clf_res["raw_PCA50"] = {"train": tr_r, "test": acc_r}
# expanded features (pairwise products) to allow non-linear boundaries
def expand(F):
    iu = np.triu_indices(F.shape[1])
    return np.hstack([F, (F[:, :, None] * F[:, None, :])[:, iu[0], iu[1]]])
Fstd = Standardizer().fit(F[train])
Fe = expand(Fstd.transform(F))
_, _, acc_e, tr_e = fit_eval(Fe[train], y[train], Fe[test], y[test], lr=0.1, n_iter=4000)
clf_res["features_quadratic"] = {"train": tr_e, "test": acc_e}
out["classifier_accuracy"] = clf_res
out["classifier_weights_features"] = {n: float(w) for n, w in zip(names, clf_f.w)}

# accuracy as a function of the step in the episode
pred = clf_f.predict(sd_f.transform(F[test]))
steps = d["step"][test]
acc_by_step = []
for k in range(0, 40):
    m_ = steps == k
    if m_.sum() > 30:
        acc_by_step.append((k, float((pred[m_] == y[test][m_]).mean()), int(m_.sum())))
out["acc_by_step"] = acc_by_step

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ks, accs, _ = zip(*acc_by_step)
ax[0].plot(ks, accs, "o-"); ax[0].axhline(.5, ls="--", c="gray")
ax[0].set_xlabel("step in episode (# detections so far)"); ax[0].set_ylabel("test accuracy")
ax[0].set_title("Which bot produced this state? (logistic regression, 11 features)")
order = np.argsort(np.abs(clf_f.w))[::-1]
ax[1].barh([names[i] for i in order][::-1], clf_f.w[order][::-1])
ax[1].set_xlabel("weight (+ => more likely Improved)")
ax[1].set_title("Logistic regression weights (standardized features)")
plt.tight_layout(); plt.savefig("results/q1_classifier.png", dpi=130); plt.close()

json.dump(out, open("results/q1_results.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
