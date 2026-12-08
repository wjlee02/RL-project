#!/usr/bin/env python3
"""Sanity check of agent_server.py on a toy contextual task with a known answer (no simulator).

Each "pick" lasts 3 steps. The context is the sign of state[0] (also painted as a bright square in the
head image, left or right half). Success at the end iff the LAST step's row w satisfies
    sign(state[0]) * mean(w[:8]) > 0.3
so the agent must read the context and push 8 of the 32 noise dims the right way. A uniform-random row
succeeds ~6% of the time. Run against a fresh agent server; reports the success rate per 100 picks.

    python toy_client.py --port 5621 --picks 1500
"""
import argparse
import pickle
import socket
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_server import _dec, _enc, _recv_exact  # noqa: E402


def rpc(sock, msg):
    p = pickle.dumps(_enc(msg), protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(p)) + p)
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    r = _dec(pickle.loads(_recv_exact(sock, n)))
    assert r.get("ok"), r
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5621)
    ap.add_argument("--picks", type=int, default=1500)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    sock = socket.create_connection(("127.0.0.1", a.port))
    hist = []
    for k in range(a.picks):
        ctx = rng.choice([-1.0, 1.0])
        head = np.zeros((64, 64, 3), np.uint8)
        head[20:44, (4 if ctx < 0 else 36):(28 if ctx < 0 else 60)] = 255
        wrist = rng.integers(0, 50, (64, 64, 3), dtype=np.uint8)
        state = rng.normal(0, 0.1, 7).astype(np.float32)
        state[0] = ctx * (0.5 + 0.5 * rng.random())
        key = f"toy|{k}"
        for q in range(3):
            w = rpc(sock, {"type": "act", "key": key, "explore": True,
                           "obs": {"head": head, "wrist": wrist, "state": state, "arm": k % 2, "qidx": q}})["w"]
        ok = float(ctx * np.mean(w[:8]) > 0.3)
        rpc(sock, {"type": "end", "key": key, "reward": ok, "terminal": True})
        hist.append(ok)
        if (k + 1) % 100 == 0:
            st = rpc(sock, {"type": "stats"})
            print(f"picks {k + 1:5d}  success(last 100) {np.mean(hist[-100:]):.2f}  "
                  f"transitions {st['n_trans']}  updates {st['updates']}", flush=True)
    # deterministic evaluation
    ev = []
    for k in range(200):
        ctx = rng.choice([-1.0, 1.0])
        head = np.zeros((64, 64, 3), np.uint8)
        head[20:44, (4 if ctx < 0 else 36):(28 if ctx < 0 else 60)] = 255
        state = rng.normal(0, 0.1, 7).astype(np.float32)
        state[0] = ctx * (0.5 + 0.5 * rng.random())
        w = rpc(sock, {"type": "act", "key": f"eval|{k}", "explore": False,
                       "obs": {"head": head, "wrist": np.zeros((64, 64, 3), np.uint8), "state": state,
                               "arm": 0, "qidx": 2}})["w"]
        rpc(sock, {"type": "end", "key": f"eval|{k}", "reward": 0.0, "terminal": False})
        ev.append(float(ctx * np.mean(w[:8]) > 0.3))
    print(f"deterministic eval success: {np.mean(ev):.2f} (uniform random ~0.06)")


if __name__ == "__main__":
    main()
