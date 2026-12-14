import re, subprocess, csv, statistics as st
from pathlib import Path
from scipy import stats

PATTERNS = {
    "AP50": r"AP@0\.5\s*:\s*([\d.]+)",
    "AP75": r"AP@0\.75\s*:\s*([\d.]+)",
    "F1_50": r"F1@0\.5\s*:\s*([\d.]+)",
    "mAP": r"mAP@\[0\.5:0\.75\]\s*:\s*([\d.]+)",
}

def ckpt_path(T, mode, seed):
    name = f"ablation_T{T}_s{seed}.pt" if mode == "tam" else f"ablation_T{T}_{mode}_s{seed}.pt"
    return Path("checkpoints") / name

configs = [(2, "tam"), (4, "tam"), (8, "tam"), (4, "last"), (4, "mean"), (4, "tam2")]
rows = {}
for T, mode in configs:
    for seed in (0, 1, 2):
        ck = ckpt_path(T, mode, seed)
        if not ck.exists():
            print("нет", ck); continue
        out = subprocess.run(["python", "evaluate.py", "--ckpt", str(ck), "--T", str(T)],
                             capture_output=True, text=True).stdout
        rows[(T, mode, seed)] = {k: float(re.search(p, out).group(1)) * 100
                                 for k, p in PATTERNS.items()}
        print(T, mode, seed, {k: round(v, 2) for k, v in rows[(T, mode, seed)].items()})

with open("results_ablation.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["T", "mode", "seed", *PATTERNS])
    for (T, mode, seed), r in rows.items():
        w.writerow([T, mode, seed, *[round(v, 2) for v in r.values()]])

print("\nT  mode   n  " + "  ".join(f"{k:>14}" for k in PATTERNS))
for T, mode in configs:
    rs = [v for (t, m, _), v in rows.items() if t == T and m == mode]
    if not rs: continue
    cells = []
    for k in PATTERNS:
        xs = [r[k] for r in rs]
        sd = st.stdev(xs) if len(xs) > 1 else 0.0
        cells.append(f"{st.mean(xs):6.1f} +- {sd:4.1f}")
    print(f"{T}  {mode:5} {len(rs)}  " + "  ".join(cells))

print("\nWelch t-test по mAP, T=4, режим vs tam:")
base = [v["mAP"] for (t, m, _), v in rows.items() if t == 4 and m == "tam"]
for mode in ("last", "mean"):
    xs = [v["mAP"] for (t, m, _), v in rows.items() if t == 4 and m == mode]
    if len(xs) > 1 and len(base) > 1:
        t_, p_ = stats.ttest_ind(xs, base, equal_var=False)
        print(f"{mode} vs tam: diff={st.mean(xs)-st.mean(base):+.2f}  t={t_:.2f}  p={p_:.3f}")