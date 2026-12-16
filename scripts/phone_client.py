"""Client of the device-in-the-loop federation (Addendum 16). Runs on the phone with Python and numpy only: listens on a TCP port, receives the
float32 global model, trains the real rows of one client at a time, and returns a bit-packed quantized update. Timing is measured on the device.
Usage (in Termux): python phone_client.py --port 8766 --data phone_iot23.npz phone_medbiot.npz"""
import argparse, json, resource, socket, struct, time
import numpy as np

T_HELLO, T_TRAIN, T_UPDATE, T_STOP, T_STATS = 1, 2, 3, 4, 5


def send(sock, typ, body):
    sock.sendall(struct.pack("!IB", len(body), typ) + body)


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
    return typ, recv_exact(sock, n)


def pack_layer(w, bits):
    """Same wire format as deploy_fl.pack_layer with float32 (min, step)."""
    w = np.asarray(w, np.float64)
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
    else:
        per = 8 // bits
        pad = (-len(q)) % per
        qq = np.concatenate([q, np.zeros(pad, np.int64)]).reshape(-1, per).astype(np.uint8)
        out = np.zeros(len(qq), np.uint8)
        for k in range(per):
            out |= qq[:, k] << (bits * k)
        codes = out.tobytes()
    return struct.pack("!Bff", bits, lo, s) + codes


def sgd_step(layers, xb, yb, lr):
    """One SGD step on the mean cross-entropy; layers = [(W out x in, b), ...] as in torch.nn.Linear."""
    acts, last = [xb], len(layers) - 1
    for j, (W, b) in enumerate(layers):
        z = acts[-1] @ W.T + b
        acts.append(np.maximum(z, 0) if j < last else z)
    z = acts[-1] - acts[-1].max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    g = p
    g[np.arange(len(yb)), yb] -= 1
    g /= len(yb)
    for j in range(last, -1, -1):
        W, b = layers[j]
        gw, gb = g.T @ acts[j], g.sum(0)
        if j > 0:
            g = (g @ W) * (acts[j] > 0)
        layers[j] = (W - lr * gw, b - lr * gb)
    return layers


def train(layers, x, y, epochs, bs, lr, rng):
    for _ in range(epochs):
        perm = rng.permutation(len(x))
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            layers = sgd_step(layers, x[idx], y[idx], lr)
    return layers


def serve(conn, datasets):
    typ, body = recv(conn)
    hello = json.loads(body)
    data = datasets[hello["dataset"]]
    dims = hello["dims"]
    shapes = [s for a, b in zip(dims[:-1], dims[1:]) for s in ((b, a), (b,))]
    sizes = [int(np.prod(s)) for s in shapes]
    cache = {}
    for c in hello["clients"]:
        cache[c] = (data[f"x{c}"].astype(np.float32), data[f"y{c}"].astype(np.int64))
    send(conn, T_HELLO, json.dumps({"ready": len(cache)}).encode())
    n_train, cpu = 0, 0.0
    while True:
        typ, body = recv(conn)
        if typ == T_STOP:
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            send(conn, T_STATS, json.dumps({"maxrss_kb": ru, "n_train": n_train, "cpu_s": cpu}).encode())
            return True
        hdr_len = struct.unpack_from("!I", body)[0]
        hdr = json.loads(body[4:4 + hdr_len])
        glob = np.frombuffer(body, "<f4", sum(sizes), 4 + hdr_len)
        t0, c0 = time.perf_counter(), time.process_time()
        flat, off = [], 0
        for s, n in zip(shapes, sizes):
            flat.append(glob[off:off + n].reshape(s).copy()); off += n
        start = [a.copy() for a in flat]
        layers = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
        x, y = cache[hdr["client"]]
        y = np.zeros_like(y) if hdr["flip"] else y
        rng = np.random.default_rng([hdr["seed"], hdr["round"], hdr["client"]])
        layers = train(layers, x, y, hdr["local_epochs"], hdr["batch_size"], hdr["lr"], rng)
        t1 = time.perf_counter()
        new = [a for pair in layers for a in pair]
        payload = b"".join(pack_layer(a - b, hdr["bits"]) for a, b in zip(new, start))
        t2 = time.perf_counter()
        cpu += time.process_time() - c0; n_train += 1
        send(conn, T_UPDATE, struct.pack("!IIIdd", hdr["client"], hdr["round"], len(x), t1 - t0, t2 - t1) + payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766); ap.add_argument("--data", nargs="+", required=True)
    a = ap.parse_args()
    datasets = {p.split("phone_")[-1].split(".npz")[0]: np.load(p) for p in a.data}
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port)); srv.listen(1)
    print("READY", list(datasets), flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        typ = None
        try:
            serve(conn, datasets)
            print("run done", flush=True)
        except ConnectionError as e:
            print("closed", e, flush=True)
        conn.close()


if __name__ == "__main__":
    main()
