"""
Step 1 - data generation.
For each of N_SHIPS random 30x30 ship layouts, sample EP_PER_SHIP (start, LostBot) pairs and run
BOTH bots on the same pairs (paired design). Every decision state is recorded.
Output: results/data.npz
"""
import numpy as np, time, sys
import p3_common as C

N_SHIPS = 40
EP_PER_SHIP = 25
rng_master = np.random.default_rng(440)

grids, locs, bots, ship_id, ep_id, step, moves_so_far, remaining, feats = ([] for _ in range(9))
episodes = []   # one row per episode
t0 = time.time()
eid = 0
for si in range(N_SHIPS):
    ship = C.Ship(seed=1000 + si)
    for e in range(EP_PER_SHIP):
        start, lost = rng_master.choice(ship.n, 2, replace=False)
        det_seed = int(rng_master.integers(1 << 30))
        for b, bot in enumerate(["baseline", "improved"]):
            rng = np.random.default_rng(det_seed)
            r = C.run_episode(ship, bot, int(start), int(lost), rng)
            episodes.append((si, eid, b, r["moves"], r["detections"], r["cost"]))
            for k, (p, loc, mv, det) in enumerate(r["states"]):
                grids.append(ship.to_grid(p).astype(np.float32))
                locs.append(ship.cells[loc])
                bots.append(b); ship_id.append(si); ep_id.append(eid)
                step.append(k); moves_so_far.append(mv)
                remaining.append(r["moves"] - mv)
                feats.append(C.state_features(ship, p, loc))
            eid += 1
    print(f"ship {si+1}/{N_SHIPS} done, states so far {len(grids)}, {time.time()-t0:.0f}s", flush=True)

np.savez_compressed(
    "results/data.npz",
    grids=np.array(grids, dtype=np.float32), locs=np.array(locs), bot=np.array(bots),
    ship=np.array(ship_id), episode=np.array(ep_id), step=np.array(step),
    moves_so_far=np.array(moves_so_far), remaining=np.array(remaining),
    feats=np.array(feats), episodes=np.array(episodes),
)
print("saved", len(grids), "states from", len(episodes), "episodes")
