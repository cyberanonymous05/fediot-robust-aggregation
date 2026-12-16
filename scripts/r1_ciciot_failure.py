"""Revision R1 (reviewer 1 comment 4): why CVA-P fails on CICIoT2023. Descriptive, from stored test runs of tests 6 and 7
(a17_test, a18_test; seeds 490-499, binary task, rebuilt subset) and the dataset itself:
  per attack family: share of test attack rows, share of training rows, number of server rows in the default draw (40 attack
  rows), clients holding the family, and the share called benign by FedAvg, server only, FLTrust, FedGreed, CVA-H and CVA-P
  without attack and (worst attacker per seed) at 60% attackers.
Usage: python3 -I scripts/r1_ciciot_failure.py -> results/tables/r1_ciciot_failure.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.data import load_nbaiot  # noqa: E402

FAM = ["benign", "ddos", "dos", "mirai", "recon", "spoofing", "web", "bruteforce"]
CVAH = "cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8"
CVAP = "cvap:lam=0,tail=0.5,z=0,ew=1"
RULES = {"FedAvg": "fedavg", "Server only": "server_only", "FLTrust": "fltrust", "FedGreed": "fedgreed", "CVA-H": CVAH, "CVA-P": CVAP}


def main():
    d = load_nbaiot(task="binary", dataset="ciciot")
    yf_tr = torch.cat([c["yf_train"] for c in d["clients"]]).numpy()
    yf_te = torch.cat([c["yf_test"] for c in d["clients"]]).numpy()
    y_tr = torch.cat([c["y_train"] for c in d["clients"]]).numpy()
    rng = np.random.default_rng(0)                                   # the loader's fixed server-row draw, first 40 per class kept
    idx = {k: rng.choice(np.where(y_tr == k)[0], size=min(80, int((y_tr == k).sum())), replace=False)[:40] for k in np.unique(y_tr)}
    root_f = yf_tr[idx[1]]
    holders = {f: sum(int((c["yf_train"] == f).sum()) >= 10 for c in d["clients"]) for f in range(len(FAM))}
    out = {"family": FAM, "train_share": {}, "test_attack_share": {}, "server_rows": {}, "clients_holding": {}, "benign_rate": {}}
    att = yf_te[yf_te > 0]
    for f in range(1, len(FAM)):
        out["train_share"][FAM[f]] = float((yf_tr == f).mean())
        out["test_attack_share"][FAM[f]] = float((att == f).mean())
        out["server_rows"][FAM[f]] = int((root_f == f).sum())
        out["clients_holding"][FAM[f]] = holders[f]
    runs = []
    for g in ("a17_test", "a18_test"):
        for p in (ROOT / "results" / "runs" / g).glob("*.json"):
            r = json.loads(p.read_text())
            if r["config"]["dataset"] == "ciciot" and "error" not in r and "benign_rate_by_class" in r["final"]:
                runs.append(r)
    for name, rule in RULES.items():
        clean = [r for r in runs if r["config"]["defense"] == rule and r["config"]["attack"] == "none"]
        att60 = defaultdict(list)
        for r in runs:
            if r["config"]["defense"] == rule and r["config"]["mal_frac"] == 0.6:
                att60[r["config"]["seed"]].append(r)
        worst = [max(v, key=lambda r: r["final"]["miss"]) for v in att60.values()]
        out["benign_rate"][name] = {
            "clean": {FAM[f]: float(np.mean([r["final"]["benign_rate_by_class"][str(f)] for r in clean])) for f in range(len(FAM))} if clean else None,
            "worst60": {FAM[f]: float(np.mean([r["final"]["benign_rate_by_class"][str(f)] for r in worst])) for f in range(len(FAM))} if worst else None,
            "n_clean": len(clean), "n_worst": len(worst),
            "miss_clean": float(np.mean([r["final"]["miss"] for r in clean])) if clean else None,
            "miss_worst60": float(np.mean([r["final"]["miss"] for r in worst])) if worst else None}
    (ROOT / "results" / "tables" / "r1_ciciot_failure.json").write_text(json.dumps(out, indent=1))
    print("family    train  test  srv  hold | " + " | ".join(f"{n[:8]:>8} c/w" for n in RULES))
    for f in range(1, len(FAM)):
        row = [f"{FAM[f]:<9} {out['train_share'][FAM[f]]:.3f} {out['test_attack_share'][FAM[f]]:.3f} {out['server_rows'][FAM[f]]:>3} {out['clients_holding'][FAM[f]]:>4} |"]
        for n in RULES:
            b = out["benign_rate"][n]
            c = b["clean"][FAM[f]] if b["clean"] else float("nan"); w = b["worst60"][FAM[f]] if b["worst60"] else float("nan")
            row.append(f"{c:5.2f}/{w:4.2f}")
        print(" ".join(row))
    print("benign FPR (1 - benign rate of benign):", {n: round(1 - b["clean"]["benign"], 3) for n, b in out["benign_rate"].items() if b["clean"]})
    print({n: (b["miss_clean"], b["miss_worst60"]) for n, b in out["benign_rate"].items()})


if __name__ == "__main__":
    main()
