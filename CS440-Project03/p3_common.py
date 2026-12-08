"""
CS440 Project 3 - shared simulation code.

This is a vectorized (numpy) port of the Project 2 Type-B code:
  - detector_type_b / update_knowledge_type_b  (probabilistic detector + Bayes update)
  - baseline_type_b  ("professor's bot": go to the most likely cell, ties -> nearest)
  - improved_type_b  ("our bot": go to argmax  P(cell) / (BFS distance + 0.5))
The decision rules are identical to Project 2; only the bookkeeping is vectorized
so that thousands of episodes can be generated quickly.
"""
import numpy as np
from collections import deque
import theShip

ALPHA = 0.15          # best alpha for Type B found in Project 2
D = 30                # ship size used in Project 2


# ----------------------------------------------------------------- ships
def make_ship(seed, D=D):
    """Project 1 ship generator. Returns grid with 1 = blocked, 0 = open (Project 2 convention)."""
    grid = np.array(theShip.generate_ship(D, seed=seed))
    return 1 - grid


class Ship:
    """Ship layout + precomputed all-pairs BFS distances between open cells."""

    def __init__(self, seed, D=D):
        self.seed = seed
        self.grid = make_ship(seed, D)
        self.D = D
        self.cells = np.argwhere(self.grid == 0)          # (n, 2) row-major order
        self.n = len(self.cells)
        self.index = -np.ones((D, D), dtype=int)
        self.index[self.cells[:, 0], self.cells[:, 1]] = np.arange(self.n)
        self.dist = self._all_pairs_bfs()                  # (n, n) int16
        # Euclidean distances (used by the detector model)
        diff = self.cells[:, None, :] - self.cells[None, :, :]
        self.euclid = np.sqrt((diff ** 2).sum(-1))

    def _all_pairs_bfs(self):
        n, D = self.n, self.D
        dist = np.full((n, n), -1, dtype=np.int16)
        for s in range(n):
            d = dist[s]
            r0, c0 = self.cells[s]
            d[s] = 0
            q = deque([(r0, c0)])
            while q:
                r, c = q.popleft()
                base = d[self.index[r, c]]
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < D and 0 <= nc < D:
                        j = self.index[nr, nc]
                        if j >= 0 and d[j] < 0:
                            d[j] = base + 1
                            q.append((nr, nc))
        if (dist < 0).any():
            raise ValueError("ship not connected")
        return dist

    def to_grid(self, p):
        """Put a length-n vector back on the D x D grid (blocked cells = 0)."""
        g = np.zeros((self.D, self.D))
        g[self.cells[:, 0], self.cells[:, 1]] = p
        return g


# ----------------------------------------------------------------- detector / Bayes
def p_ping(ship, loc):
    """P(ping | LostBot in each cell) for a locator at cell index `loc` (Project 2 formula)."""
    return np.exp(-ALPHA * (ship.euclid[loc] - 1.0))


def detect(ship, loc, lost, rng):
    if loc == lost:
        return "FOUND"
    pp = np.exp(-ALPHA * (ship.euclid[loc, lost] - 1.0))
    return "PING" if rng.random() < pp else "NO PING"


def bayes_update(ship, p, loc, result):
    pp = p_ping(ship, loc)
    like = pp if result == "PING" else 1.0 - pp
    new = p * like
    new[loc] = 0.0
    s = new.sum()
    if s <= 0:
        raise RuntimeError("Observation has zero probability.")
    return new / s


# ----------------------------------------------------------------- the two bots' target rules
def target_baseline(ship, p, loc, rng):
    """Professor's bot: most likely cell; ties broken by nearest BFS distance, then random."""
    p2 = p.copy()
    p2[loc] = -1
    m = p2.max()
    cand = np.flatnonzero(np.abs(p2 - m) < 1e-12)
    d = ship.dist[loc, cand]
    cand = cand[d == d.min()]
    return int(rng.choice(cand))


def target_improved(ship, p, loc, rng=None):
    """Our bot: argmax P(cell) / (distance + 0.5) (first max in row-major order, like Project 2)."""
    score = p / (ship.dist[loc].astype(float) + 0.5)
    score[loc] = -1
    score[p <= 0] = -1
    return int(np.argmax(score))


BOTS = {"baseline": target_baseline, "improved": target_improved}


# ----------------------------------------------------------------- episodes
def run_episode(ship, bot, start, lost, rng, p0=None, record=True, max_steps=20000):
    """
    Run one search.  A 'state' is recorded at every decision point, i.e. after the Bayes
    update and before choosing the next target: (probabilities, bot location, moves so far).
    Returns dict with totals and the list of recorded states.
    """
    choose = BOTS[bot]
    p = np.full(ship.n, 1.0 / ship.n) if p0 is None else p0.copy()
    loc = start
    moves = detections = 0
    states = []
    for _ in range(max_steps):
        res = detect(ship, loc, lost, rng)
        detections += 1
        if res == "FOUND":
            break
        p = bayes_update(ship, p, loc, res)
        if record:
            states.append((p.astype(np.float32), loc, moves, detections))
        tgt = choose(ship, p, loc, rng)
        moves += int(ship.dist[loc, tgt])
        loc = tgt
    else:
        raise RuntimeError("episode did not finish")
    return {"moves": moves, "detections": detections,
            "cost": moves + 0.5 * detections, "states": states}


def rollout_from_state(ship, bot, p, loc, rng, n_rollouts=30):
    """
    Monte-Carlo estimate of E[remaining moves | state]: sample the LostBot position from the
    current belief p, then continue the search with the same bot.
    """
    out = []
    for _ in range(n_rollouts):
        lost = int(rng.choice(ship.n, p=p / p.sum()))
        # continue: the bot first chooses its next target from the current state
        tgt = BOTS[bot](ship, p, loc, rng)
        first = int(ship.dist[loc, tgt])
        r = run_episode(ship, bot, tgt, lost, rng, p0=p, record=False)
        out.append(first + r["moves"])
    return np.array(out)


# ----------------------------------------------------------------- state features
def entropy(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


FEATURE_NAMES = [
    "entropy", "max_prob", "dist_to_argmax",
    "exp_dist", "std_dist", "mass_d<=5", "mass_d<=10", "mass_d<=20",
    "spatial_spread", "frac_above_uniform", "ratio_score_best",
]


def state_features(ship, p, loc):
    """Hand-crafted, layout-independent summary of a state (bot-centred)."""
    p = p.astype(float)
    d = ship.dist[loc].astype(float)
    H = entropy(p)
    am = int(np.argmax(p))
    ed = float((p * d).sum())
    sd = float(np.sqrt(max((p * d ** 2).sum() - ed ** 2, 0)))
    rc = ship.cells.astype(float)
    mu = (p[:, None] * rc).sum(0)
    spread = float(np.sqrt((p * ((rc - mu) ** 2).sum(1)).sum()))
    score = p / (d + 0.5)
    score[loc] = 0
    return np.array([
        H, p.max(), d[am], ed, sd,
        p[d <= 5].sum(), p[d <= 10].sum(), p[d <= 20].sum(),
        spread, (p > 1.0 / ship.n).mean(), score.max() * 100,
    ])
