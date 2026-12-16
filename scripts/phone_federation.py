"""Server of the device-in-the-loop federation (Addendum 16). The clients of the lowest-bit tier run on a phone (scripts/phone_client.py) and exchange
the float32 global model and bit-packed updates with this process over Wi-Fi TCP; the other clients train in this process and are not timed. The rules, client
selection and evaluation are those of fedq.fl.run. Descriptive: no hypothesis. Export data first with --export.
Usage: python3 -I scripts/phone_federation.py --export iot23 | python3 -I scripts/phone_federation.py --phone-ip 192.168.100.19 --dataset iot23 --defense fedavg --attack none --seed 480
       -> results/device_federation/<dataset>_<defense>_<attack>_<seed>.json"""
import argparse, json, socket, struct, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "device_federation"
RULES = {"fedavg": "FedAvg", "fltrust": "FLTrust", "cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8": "cvah"}


def export(ds):
    import run_grid as rg
    data = rg.get_data("binary", ds)
    arr = {}
    for i, c in enumerate(data["clients"]):
        arr[f"x{i}"], arr[f"y{i}"] = c["x_train"].numpy().astype(np.float32), c["y_train"].numpy().astype(np.int8)
    p = ROOT / "results" / "device_federation" / f"phone_{ds}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **arr)
    print(p, p.stat().st_size)


def run_one(a):
    import torch
    import deploy_fl as DF
    import run_grid as rg
    from fedq import validated as V
    from fedq.fl import Config, aggregate, assign_tiers, evaluate, flatten, get_params, local_train, make_model, noise_energy, pick_malicious, run, set_params, stream, unflatten
    torch.set_num_threads(1)
    attack, frac = a.attack, (0.3 if a.attack == "evade" else 0.0)
    meta, _ = rg.mk(a.dataset, "binary", "mixed", a.seed, "test", defense=a.defense, attack=attack, mal_frac=frac)
    meta.pop("bits_setting"); meta["rounds"] = a.rounds
    if "hidden" in meta:
        meta["hidden"] = tuple(meta["hidden"])
    cfg = Config(**meta)
    data = rg.get_data("binary", a.dataset)
    sel_rng, tier_rng, mal_rng = stream(cfg.seed, 3), stream(cfg.seed, 1), stream(cfg.seed, 2)
    torch.manual_seed(cfg.seed)
    ry = data["root"]["y"].numpy()
    keep = np.concatenate([np.where(ry == k)[0][:cfg.root_per_class] for k in np.unique(ry)])
    root = {"x": data["root"]["x"][keep], "y": data["root"]["y"][keep]}
    n = len(data["clients"])
    model = make_model(data["n_features"], data["n_classes"], cfg.hidden)
    shapes = [p.shape for p in model.parameters()]; sizes = [int(np.prod(s)) for s in shapes]
    glob = get_params(model)
    tiers = assign_tiers(n, cfg.tier_mix, tier_rng)
    bits_of = {t: cfg.tier_bits[t] for t in set(tiers)}
    mal = pick_malicious(tiers, cfg, mal_rng)
    on_phone = [i for i, t in enumerate(tiers) if t == "mcu"]
    state = {}
    if V.needs_root(cfg.defense):
        state["root_xy"] = (root["x"].numpy().astype(np.float64), root["y"].numpy())
    sock = socket.create_connection((a.phone_ip, a.port), timeout=120)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    dims = [data["n_features"], *cfg.hidden, data["n_classes"]]
    DF.send(sock, DF.T_HELLO, json.dumps({"dataset": a.dataset, "dims": dims, "clients": on_phone}).encode())
    DF.recv(sock)
    train_ms, pack_ms, net_ms, rows, up_wire, down_wire, n_phone, srv_ms, round_s = [], [], [], [], 0, 0, [], [], []
    fmt = "!IIIdd"
    for r in range(cfg.rounds):
        t_round = time.time()
        ids = np.sort(sel_rng.choice(n, size=min(cfg.clients_per_round, n), replace=False))
        recv32 = [g.astype(np.float32).astype(np.float64) for g in glob]
        gbytes = np.concatenate([g.ravel() for g in glob]).astype("<f4").tobytes()
        deq, w, noise = [], [], []
        k_phone = 0
        for i in ids:
            i, bits = int(i), int(bits_of[tiers[int(i)]])
            if tiers[i] == "mcu":
                hdr = json.dumps({"client": i, "round": r, "seed": cfg.seed, "bits": bits, "flip": bool(mal[i]), "local_epochs": cfg.local_epochs,
                                  "batch_size": cfg.batch_size, "lr": cfg.lr}).encode()
                t0 = time.perf_counter()
                down_wire += DF.send(sock, DF.T_TRAIN, struct.pack("!I", len(hdr)) + hdr + gbytes)
                typ, body, nb = DF.recv(sock)
                dt = time.perf_counter() - t0
                cid, rr, nrows, tt, tp = struct.unpack_from(fmt, body)
                assert cid == i and rr == r
                up_wire += nb; train_ms.append(tt * 1e3); pack_ms.append(tp * 1e3); net_ms.append((dt - tt - tp) * 1e3); rows.append(nrows); k_phone += 1
                off, nw = struct.calcsize(fmt), nrows
            else:
                c = data["clients"][i]
                set_params(model, recv32)
                y = torch.zeros_like(c["y_train"]) if mal[i] else c["y_train"]
                gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + i)
                local_train(model, c["x_train"], y, cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
                body = b"".join(DF.pack_layer(x - z, bits, "f4") for x, z in zip(get_params(model), recv32))
                off, nw = 0, len(c["x_train"])
            layers, steps = [], []
            for sz in sizes:
                v, st, off = DF.unpack_layer(body, off, sz, "f4")
                layers.append(v); steps.append(st)
            deq.append(np.concatenate(layers)); w.append(nw); noise.append(noise_energy(sizes, steps))
        n_phone.append(k_phone)
        deq, w, noise = np.stack(deq), np.array(w, float), np.array(noise)
        info = {"noise": noise, "ids": ids, "glob": flatten(glob), "shapes": shapes, "f_frac": cfg.f_frac, "bits": [bits_of[tiers[int(i)]] for i in ids]}
        if cfg.defense == "fltrust" or V.needs_root(cfg.defense):
            set_params(model, recv32)
            gen = torch.Generator().manual_seed(int(cfg.seed) * 1_000_003 + r * 1009 + 99_991)
            local_train(model, root["x"], root["y"], cfg.local_epochs, cfg.batch_size, cfg.lr, gen)
            info["root_update"] = flatten([x - z for x, z in zip(get_params(model), recv32)])
        ts = time.perf_counter()
        agg, _ = aggregate(deq, w, ids, noise, info, state, None, cfg.defense, commit=True)
        srv_ms.append((time.perf_counter() - ts) * 1e3)
        glob = [g + d for g, d in zip(glob, unflatten(agg, shapes))]
        round_s.append(time.time() - t_round)
    DF.send(sock, DF.T_STOP, b"")
    _, body, _ = DF.recv(sock)
    stats = json.loads(body); sock.close()
    set_params(model, glob)
    final = evaluate(model, data, tiers, "test")
    sim = run(cfg, data)
    pct = lambda v, q: float(np.percentile(v, q))
    out = {"dataset": a.dataset, "defense": a.defense, "attack": attack, "mal_frac": frac, "seed": a.seed, "rounds": a.rounds, "final": final, "simulator_final": sim["final"],
           "phone": {"clients_hosted": len(on_phone), "n_clients": n, "attackers_on_phone": int(mal[on_phone].sum()), "attackers": int(mal.sum()), "updates": len(train_ms), "phone_updates_per_round": float(np.mean(n_phone)),
                     "rows_mean": float(np.mean(rows)), "train_ms_median": pct(train_ms, 50), "train_ms_p95": pct(train_ms, 95), "train_ms_per_row_median": float(np.median(np.array(train_ms) / np.array(rows))),
                     "pack_ms_median": pct(pack_ms, 50), "wifi_ms_median": pct(net_ms, 50), "wifi_ms_p95": pct(net_ms, 95), "maxrss_mb": stats["maxrss_kb"] / 1024, "phone_cpu_s": stats["cpu_s"]},
           "bytes_up_wire": up_wire, "bytes_down_wire": down_wire, "up_per_update": up_wire / len(train_ms), "server_ms_median": pct(srv_ms, 50), "server_ms_max": max(srv_ms)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.dataset}_{RULES[a.defense]}_{attack}_{a.seed}.json").write_text(json.dumps(out, indent=1, default=float))
    print(a.dataset, RULES[a.defense], attack, a.seed, "f1", round(final["f1"], 3), "miss", round(final["miss"], 3), "sim f1", round(sim["final"]["f1"], 3), "sim miss", round(sim["final"]["miss"], 3),
          "train ms", round(out["phone"]["train_ms_median"], 2), "wifi ms", round(out["phone"]["wifi_ms_median"], 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export"); ap.add_argument("--phone-ip", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--dataset", default="iot23"); ap.add_argument("--defense", default="fedavg"); ap.add_argument("--attack", default="none")
    ap.add_argument("--seed", type=int, default=480); ap.add_argument("--rounds", type=int, default=100)
    a = ap.parse_args()
    export(a.export) if a.export else run_one(a)


if __name__ == "__main__":
    main()
