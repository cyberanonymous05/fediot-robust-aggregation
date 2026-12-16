"""Multi-process TCP deployment of the federated protocol, to validate the simulator and to measure what simulation
cannot: bytes on the wire, per-round latency, client compute time and memory.

The server and the client hosts are separate OS processes that communicate only through TCP sockets on localhost.
Each host process serves a subset of the clients (one at a time, as one device would), loads only its own clients'
training rows, trains with the simulator's local_train, quantizes every layer at its tier's bit-width and sends the
packed integer codes (b bits per value) plus the per-layer minimum and step. The server keeps the global model, picks
clients with the same random streams as fl.run, dequantizes, aggregates with the same rule and evaluates.
Modes: exact   - global model sent as float64 and per-layer (min, step) as float64: must reproduce fl.run bitwise;
       real    - global model float32 and (min, step) float32, as a deployment would send them.
Usage: python3 -I scripts/deploy_fl.py --dataset iot23 --task binary --defense median --seed 410 --hosts 5 --mode exact
       -> results/deploy/<dataset>_<task>_<defense>_<attack>_<mode>_<seed>.json"""
import argparse, json, os, resource, socket, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

# ---- framing: 4-byte big-endian length, 1-byte type, body
T_HELLO, T_TRAIN, T_UPDATE, T_STOP, T_STATS = 1, 2, 3, 4, 5


def send(sock, typ, body):
    sock.sendall(struct.pack("!IB", len(body), typ) + body)
    return 5 + len(body)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def recv(sock):
    n, typ = struct.unpack("!IB", recv_exact(sock, 5))
    return typ, recv_exact(sock, n), 5 + n


# ---- payload codec: per layer [bits u8][min][step][codes]
def pack_layer(w, bits, ftype):
    w = np.asarray(w, np.float64)
    if bits >= 32:
        return struct.pack("!B", 32) + w.astype("<f4").tobytes()
    lo, hi = float(w.min()), float(w.max())
    levels = (1 << bits) - 1
    if hi == lo:
        q, s = np.zeros(w.size, np.int64), 0.0
    else:
        s = (hi - lo) / levels
        q = np.clip(np.rint((w.ravel() - lo) / s), 0, levels).astype(np.int64)
    if bits == 16:
        codes = q.astype("<u2").tobytes()
    elif bits == 8:
        codes = q.astype(np.uint8).tobytes()
    else:                                                    # 2 or 4 bits: several codes per byte
        per = 8 // bits
        qq = np.concatenate([q, np.zeros((-len(q)) % per, np.int64)]).reshape(-1, per)
        codes = np.sum(qq << (bits * np.arange(per)), axis=1).astype(np.uint8).tobytes()
    f = "d" if ftype == "f8" else "f"
    return struct.pack(f"!B{f}{f}", bits, lo, s) + codes


def unpack_layer(buf, off, n, ftype):
    bits = buf[off]; off += 1
    if bits == 32:
        v = np.frombuffer(buf, "<f4", n, off).astype(np.float64)
        return v, 0.0, off + 4 * n
    f = "d" if ftype == "f8" else "f"
    lo, s = struct.unpack_from(f"!{f}{f}", buf, off); off += struct.calcsize(f"!{f}{f}")
    if bits == 16:
        q = np.frombuffer(buf, "<u2", n, off).astype(np.int64); off += 2 * n
    elif bits == 8:
        q = np.frombuffer(buf, np.uint8, n, off).astype(np.int64); off += n
    else:
        per = 8 // bits; nb = -(-n // per)
        b = np.frombuffer(buf, np.uint8, nb, off).astype(np.int64); off += nb
        q = ((b[:, None] >> (bits * np.arange(per))) & ((1 << bits) - 1)).ravel()[:n]
    return (q * s + lo if s else np.full(n, lo)), s, off


# ---- client host process
def host_main(args):
    import torch
    from fedq.fl import Config, flatten, get_params, local_train, make_model, set_params
    import run_grid as rg
    torch.set_num_threads(1)
    data = rg.get_data(args.task, args.dataset)
    mine = [int(i) for i in args.clients.split(",")]
    for i, c in enumerate(data["clients"]):                 # a device keeps only its own rows
        if i not in mine:
            data["clients"][i] = None
    model = make_model(data["n_features"], data["n_classes"], tuple(args.hidden))
    shapes = [p.shape for p in model.parameters()]; sizes = [int(np.prod(s)) for s in shapes]
    ft = "f8" if args.mode == "exact" else "f4"
    sock = socket.create_connection(("127.0.0.1", args.port))
    send(sock, T_HELLO, json.dumps({"clients": mine, "pid": os.getpid()}).encode())
    cpu = 0.0
    while True:
        typ, body, _ = recv(sock)
        if typ == T_STOP:
            ru = resource.getrusage(resource.RUSAGE_SELF)
            send(sock, T_STATS, json.dumps({"pid": os.getpid(), "maxrss": ru.ru_maxrss, "train_cpu_s": cpu}).encode())
            return
        hdr_len = struct.unpack_from("!I", body)[0]
        hdr = json.loads(body[4:4 + hdr_len]); off = 4 + hdr_len
        glob = np.frombuffer(body, "<f8" if ft == "f8" else "<f4", sum(sizes), off).astype(np.float64)
        recv_layers, i0 = [], 0
        for sh, n in zip(shapes, sizes):
            recv_layers.append(glob[i0:i0 + n].reshape(sh)); i0 += n
        cid, r, seed, bits = hdr["client"], hdr["round"], hdr["seed"], hdr["bits"]
        c = data["clients"][cid]
        t0 = time.process_time()
        set_params(model, recv_layers)
        gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + r * 1009 + int(cid))
        local_train(model, c["x_train"], c["y_train"], hdr["local_epochs"], hdr["batch_size"], hdr["lr"], gen)
        upd = [a - b for a, b in zip(get_params(model), recv_layers)]
        payload = b"".join(pack_layer(u, bits, ft) for u in upd)
        cpu += time.process_time() - t0
        send(sock, T_UPDATE, struct.pack("!IIId", cid, r, len(c["x_train"]), time.process_time() - t0) + payload)


# ---- server
def server_main(args):
    import torch
    from fedq import defenses as D
    from fedq.fl import (Config, aggregate, assign_tiers, evaluate, flatten, get_params, make_model, noise_energy,
                         pick_malicious, run, set_params, stream, unflatten)
    import run_grid as rg
    torch.set_num_threads(1)
    meta, _ = rg.mk(args.dataset, args.task, args.bits, args.seed, "test", defense=args.defense, attack="none", mal_frac=0.0)
    meta.pop("bits_setting"); meta["hidden"] = tuple(args.hidden); meta["rounds"] = args.rounds
    cfg = Config(**meta)
    data = rg.get_data(args.task, args.dataset)
    n = len(data["clients"])
    sel_rng, tier_rng = stream(cfg.seed, 3), stream(cfg.seed, 1)
    torch.manual_seed(cfg.seed)
    model = make_model(data["n_features"], data["n_classes"], cfg.hidden)
    shapes = [p.shape for p in model.parameters()]; sizes = [int(np.prod(s)) for s in shapes]
    glob = get_params(model)
    tiers = assign_tiers(n, cfg.tier_mix, tier_rng)
    bits_of = {t: (cfg.uniform_bits or cfg.tier_bits[t]) for t in set(tiers)}
    ft = "f8" if args.mode == "exact" else "f4"

    lsock = socket.socket(); lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(("127.0.0.1", 0)); lsock.listen(64); port = lsock.getsockname()[1]
    groups = [list(range(n))[h::args.hosts] for h in range(args.hosts)]
    procs = [subprocess.Popen([sys.executable, "-I", __file__, "--host-worker", "--port", str(port), "--clients", ",".join(map(str, g)),
                               "--dataset", args.dataset, "--task", args.task, "--mode", args.mode, "--hidden", *map(str, args.hidden)])
             for g in groups]
    conn_of = {}
    for _ in procs:
        s, _ = lsock.accept()
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        typ, body, _ = recv(s)
        for c in json.loads(body)["clients"]:
            conn_of[c] = s
    up_wire = down_wire = up_payload = 0
    round_s, client_s, state = [], [], {}
    model_bytes = sum(sizes) * (8 if ft == "f8" else 4)
    for r in range(cfg.rounds):
        t_round = time.time()
        ids = np.sort(sel_rng.choice(n, size=min(cfg.clients_per_round, n), replace=False))
        gbytes = np.concatenate([g.ravel() for g in glob]).astype("<f8" if ft == "f8" else "<f4").tobytes()
        for i in ids:                                       # one TRAIN message per selected client
            hdr = json.dumps({"client": int(i), "round": r, "seed": cfg.seed, "bits": int(bits_of[tiers[i]]),
                              "local_epochs": cfg.local_epochs, "batch_size": cfg.batch_size, "lr": cfg.lr}).encode()
            down_wire += send(conn_of[int(i)], T_TRAIN, struct.pack("!I", len(hdr)) + hdr + gbytes)
        got = {}
        pending = set(int(i) for i in ids)
        while pending:
            for c in list(pending):
                s = conn_of[c]
                typ, body, nbytes = recv(s)
                cid, rr, nrows, ct = struct.unpack_from("!IIId", body)
                assert rr == r
                off, layers, steps = struct.calcsize("!IIId"), [], []
                for sz in sizes:
                    v, st, off = unpack_layer(body, off, sz, ft)
                    layers.append(v); steps.append(st)
                got[cid] = (np.concatenate(layers), steps, nrows)
                up_wire += nbytes; up_payload += len(body) - struct.calcsize("!IIId"); client_s.append(ct)
                pending.discard(cid)
        deq = np.stack([got[int(i)][0] for i in ids]); w = np.array([got[int(i)][2] for i in ids], float)
        noise = np.array([noise_energy(sizes, got[int(i)][1]) for i in ids])
        info = {"noise": noise, "ids": ids, "glob": flatten(glob), "shapes": shapes, "f_frac": cfg.f_frac,
                "bits": [bits_of[tiers[i]] for i in ids]}
        agg, _ = aggregate(deq, w, ids, noise, info, state, None, cfg.defense, commit=True)
        glob = [g + d for g, d in zip(glob, unflatten(agg, shapes))]
        round_s.append(time.time() - t_round)
    stats = []
    for s in set(conn_of.values()):
        send(s, T_STOP, b"")
        typ, body, _ = recv(s)
        stats.append(json.loads(body))
    for p in procs:
        p.wait()
    set_params(model, glob)
    final = evaluate(model, data, tiers, "test")
    sim = run(cfg, data) if args.compare else None
    out = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()}, "final": final,
           "bytes_up_wire": up_wire, "bytes_up_payload": up_payload, "bytes_down_wire": down_wire,
           "model_bytes_down": model_bytes, "round_s_mean": float(np.mean(round_s)), "round_s_p95": float(np.percentile(round_s, 95)),
           "client_train_cpu_s_mean": float(np.mean(client_s)), "client_train_cpu_s_p95": float(np.percentile(client_s, 95)),
           "host_maxrss_mb": [h["maxrss"] / 2 ** 20 for h in stats], "n_hosts": len(stats), "n_params": int(sum(sizes))}
    if sim is not None:
        out["simulator"] = {"f1": sim["final"]["f1"], "miss": sim["final"]["miss"], "bytes_up": sim["bytes_up"]}
        out["f1_equal"] = bool(sim["final"]["f1"] == final["f1"]); out["miss_equal"] = bool(sim["final"]["miss"] == final["miss"])
        out["f1_abs_diff"] = abs(sim["final"]["f1"] - final["f1"])
    d = ROOT / "results" / "deploy"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{args.dataset}_{args.task}_{args.defense}_{args.mode}_{args.seed}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in out if k not in ("config",)}, default=float)[:1200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-worker", action="store_true"); ap.add_argument("--port", type=int); ap.add_argument("--clients")
    ap.add_argument("--dataset", default="iot23"); ap.add_argument("--task", default="binary"); ap.add_argument("--defense", default="fedavg")
    ap.add_argument("--bits", default="mixed"); ap.add_argument("--seed", type=int, default=410); ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--hosts", type=int, default=5); ap.add_argument("--mode", default="exact", choices=["exact", "real"])
    ap.add_argument("--hidden", type=int, nargs="*", default=[64, 32]); ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    host_main(a) if a.host_worker else server_main(a)


if __name__ == "__main__":
    main()
