"""Minimal ByteTrack-style tracker (IoU + linear motion, no appearance) and MOT metrics
(IDF1, MOTA, ID switches) + temporal-stability metrics. Pure numpy/scipy."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9)


class Track:
    _n = 0
    def __init__(self, box, score):
        Track._n += 1; self.id = Track._n
        self.box = box.copy(); self.vel = np.zeros(4); self.lost = 0; self.hits = 1; self.score = score
    def predict(self):
        return self.box + self.vel
    def update(self, box, score):
        self.vel = 0.7 * self.vel + 0.3 * (box - self.box)
        self.box = box.copy(); self.lost = 0; self.hits += 1; self.score = score
    def miss(self):
        self.box = self.box + self.vel; self.lost += 1


def _assign(tracks, boxes, thr):
    if not tracks or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    iou = iou_mat(np.array([t.predict() for t in tracks]), boxes)
    r, c = linear_sum_assignment(-iou)
    m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
    mi = {i for i, _ in m}; mj = {j for _, j in m}
    return m, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(boxes)) if j not in mj]


def run_tracker(dets, high=0.5, low=0.1, match_thr=0.3, max_lost=30, min_hits=2):
    """dets: list over frames of (boxes[N,4], scores[N]). Returns list over frames of (ids[M], boxes[M,4])."""
    Track._n = 0
    tracks, out = [], []
    for boxes, scores in dets:
        boxes = np.asarray(boxes, float).reshape(-1, 4); scores = np.asarray(scores, float).reshape(-1)
        hi = scores >= high; lo = (scores >= low) & ~hi
        hb, hs, lb, ls = boxes[hi], scores[hi], boxes[lo], scores[lo]
        m, ut, uh = _assign(tracks, hb, match_thr)
        for i, j in m: tracks[i].update(hb[j], hs[j])
        rest = [tracks[i] for i in ut]
        m2, ut2, _ = _assign(rest, lb, 0.5)
        for i, j in m2: rest[i].update(lb[j], ls[j])
        for i in ut2: rest[i].miss()
        for j in uh:
            if hs[j] >= high: tracks.append(Track(hb[j], hs[j]))
        tracks = [t for t in tracks if t.lost <= max_lost]
        out.append((np.array([t.id for t in tracks if t.lost == 0 and t.hits >= min_hits]),
                    np.array([t.box for t in tracks if t.lost == 0 and t.hits >= min_hits]).reshape(-1, 4)))
    return out


def mot_metrics(gt, hyp, thr=0.5):
    """gt/hyp: list over frames of (ids, boxes). CLEAR-MOT (MOTA, IDsw) + IDF1."""
    tot_gt = tot_hyp = fp = fn = idsw = 0
    last = {}                                   # gt id -> last matched hyp id
    pairs = {}                                  # (gt id, hyp id) -> frames matched (for IDF1)
    prev = {}
    for (gi, gb), (hi, hb) in zip(gt, hyp):
        gi = list(gi); hi = list(hi); tot_gt += len(gi); tot_hyp += len(hi)
        iou = iou_mat(np.asarray(gb).reshape(-1, 4), np.asarray(hb).reshape(-1, 4))
        for a in range(len(gi)):                # IDF1 co-occurrence (IoU only, no continuity)
            for b in range(len(hi)):
                if iou[a, b] >= thr: pairs[(gi[a], hi[b])] = pairs.get((gi[a], hi[b]), 0) + 1
        matched = {}
        for a, g in enumerate(gi):              # keep previous correspondences first
            if g in prev and prev[g] in hi:
                b = hi.index(prev[g])
                if iou[a, b] >= thr and b not in matched.values(): matched[a] = b
        ra = [a for a in range(len(gi)) if a not in matched]; rb = [b for b in range(len(hi)) if b not in matched.values()]
        if ra and rb:
            sub = iou[np.ix_(ra, rb)]; r, c = linear_sum_assignment(-sub)
            for i, j in zip(r, c):
                if sub[i, j] >= thr: matched[ra[i]] = rb[j]
        for a, b in matched.items():
            g, h = gi[a], hi[b]
            if g in last and last[g] != h: idsw += 1
            last[g] = h
        prev = {gi[a]: hi[b] for a, b in matched.items()}
        fp += len(hi) - len(matched); fn += len(gi) - len(matched)
    gids = sorted({g for g, _ in pairs}); hids = sorted({h for _, h in pairs})
    idtp = 0
    if gids and hids:
        M = np.zeros((len(gids), len(hids)))
        for (g, h), n in pairs.items(): M[gids.index(g), hids.index(h)] = n
        r, c = linear_sum_assignment(-M); idtp = int(M[r, c].sum())
    idf1 = 2 * idtp / max(tot_gt + tot_hyp, 1)
    return {'IDF1': 100 * idf1, 'MOTA': 100 * (1 - (fn + fp + idsw) / max(tot_gt, 1)), 'IDsw': idsw,
            'FP': fp, 'FN': fn, 'GT': tot_gt, 'pred_dets': tot_hyp,
            'gt_tracks': len({g for ids, _ in gt for g in ids}), 'hyp_tracks': len({h for ids, _ in hyp for h in ids})}


def flicker(gt, dets, conf=0.5, thr=0.5):
    """Detection-level stability (no tracker): among GT objects detected at t-1 AND t+1, the share missed
    at t. Needs GT ids. Lower is better."""
    hit = []
    for (gi, gb), (boxes, scores) in zip(gt, dets):
        boxes = np.asarray(boxes, float).reshape(-1, 4)[np.asarray(scores) >= conf]
        iou = iou_mat(np.asarray(gb).reshape(-1, 4), boxes)
        hit.append({g: bool(len(boxes) and iou[a].max() >= thr) for a, g in enumerate(gi)})
    miss = tot = 0
    for t in range(1, len(hit) - 1):
        for g, h in hit[t].items():
            if hit[t - 1].get(g) and hit[t + 1].get(g):
                tot += 1; miss += (not h)
    return 100 * miss / max(tot, 1), tot


def hota_metrics(gt, hyp):
    """HOTA (Luiten et al., IJCV 2021) following the TrackEval reference implementation.
    gt/hyp: list over frames of (ids, boxes[N,4] xyxy). Averaged over alpha = 0.05..0.95 (19 values).
    Returns HOTA, DetA, AssA, LocA (percent)."""
    eps = np.finfo(float).eps
    alphas = np.arange(0.05, 0.99, 0.05)
    gmap = {g: i for i, g in enumerate(sorted({g for ids, _ in gt for g in ids}))}
    hmap = {h: i for i, h in enumerate(sorted({int(h) for ids, _ in hyp for h in ids}))}
    G, Hn = len(gmap), len(hmap)
    sims, gi_l, hi_l = [], [], []
    pot = np.zeros((G, Hn)); gcount = np.zeros(G); hcount = np.zeros(Hn)
    for (gi, gb), (hi, hb) in zip(gt, hyp):
        gi = np.array([gmap[g] for g in gi], int); hi = np.array([hmap[int(h)] for h in hi], int)
        sim = iou_mat(np.asarray(gb, float).reshape(-1, 4), np.asarray(hb, float).reshape(-1, 4))
        sims.append(sim); gi_l.append(gi); hi_l.append(hi)
        if len(gi) and len(hi):
            den = sim.sum(0)[None] + sim.sum(1)[:, None] - sim
            sj = np.zeros_like(sim); m = den > eps; sj[m] = sim[m] / den[m]
            pot[gi[:, None], hi[None, :]] += sj
        gcount[gi] += 1; hcount[hi] += 1
    glob = pot / np.maximum(1, gcount[:, None] + hcount[None, :] - pot)
    A = len(alphas)
    tp = np.zeros(A); fn = np.zeros(A); fp = np.zeros(A); loc = np.zeros(A)
    mc = np.zeros((A, G, Hn))
    for sim, gi, hi in zip(sims, gi_l, hi_l):
        if len(gi) == 0: fp += len(hi); continue
        if len(hi) == 0: fn += len(gi); continue
        score = glob[gi[:, None], hi[None, :]] * (sim >= eps)
        r, c = linear_sum_assignment(-score)
        ok = score[r, c] > 0 + eps
        r, c = r[ok], c[ok]
        s = sim[r, c]
        for a, al in enumerate(alphas):
            keep = s >= al - eps
            n = int(keep.sum())
            tp[a] += n; fn[a] += len(gi) - n; fp[a] += len(hi) - n; loc[a] += s[keep].sum()
            mc[a][gi[r[keep]], hi[c[keep]]] += 1
    assa = np.zeros(A)
    for a in range(A):
        ass = mc[a] / np.maximum(1, gcount[:, None] + hcount[None, :] - mc[a])
        assa[a] = (mc[a] * ass).sum() / max(1, tp[a])
    deta = tp / np.maximum(1, tp + fn + fp)
    hota = np.sqrt(deta * assa)
    return {'HOTA': float(100 * hota.mean()), 'DetA': float(100 * deta.mean()), 'AssA': float(100 * assa.mean()),
            'LocA': float(100 * (loc / np.maximum(1, tp)).mean())}
