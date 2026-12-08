#!/usr/bin/env python3
"""Simulator side of the DSRL agent server: the client and the per-pick bookkeeping.

  1. before each steered VLA query:  w = client.act(key, obs)        -> the query's initial noise
  2. when the grasp check reads the pick:  client.end(key, reward=held)  (terminal)
  3. a pick that ends without a check (stall, time-out, a new pick of the same arm starts first):
                                           client.end(key, reward=0)     (terminal, counted as a failure)
One key per pick of one arm (e.g. "<run>|<episode>|<env seed>|<arm>|<pick number>").
Used by environment/pick_env.py.
"""
import pickle
import socket
import struct

import numpy as np


def _enc(o):
    if isinstance(o, np.ndarray):
        return {"__np__": True, "bytes": o.tobytes(), "dtype": str(o.dtype), "shape": o.shape}
    if isinstance(o, dict):
        return {k: _enc(v) for k, v in o.items()}
    return o


def _dec(o):
    if isinstance(o, dict):
        if o.get("__np__") is True:
            return np.frombuffer(o["bytes"], dtype=np.dtype(o["dtype"])).reshape(o["shape"]).copy()
        return {k: _dec(v) for k, v in o.items()}
    return o


class DSRLClient:
    def __init__(self, host="127.0.0.1", port=5620, explore=True):
        self.sock = socket.create_connection((host, port))
        self.explore = explore                       # False = deterministic evaluation

    def _rpc(self, msg):
        p = pickle.dumps(_enc(msg), protocol=pickle.HIGHEST_PROTOCOL)
        self.sock.sendall(struct.pack("!Q", len(p)) + p)
        n = struct.unpack("!Q", self._recv(8))[0]
        r = _dec(pickle.loads(self._recv(n)))
        if not r.get("ok"):
            raise RuntimeError(r.get("err"))
        return r

    def _recv(self, n):
        b = b""
        while len(b) < n:
            c = self.sock.recv(n - len(b))
            if not c:
                raise ConnectionError("agent closed the connection")
            b += c
        return b

    def act(self, key, head64, wrist64, arm_state7, arm, qidx):
        obs = {"head": np.asarray(head64, np.uint8), "wrist": np.asarray(wrist64, np.uint8),
               "state": np.asarray(arm_state7, np.float32), "arm": int(arm), "qidx": int(qidx)}
        return np.asarray(self._rpc({"type": "act", "key": key, "obs": obs, "explore": self.explore})["w"], np.float32)

    def end(self, key, reward, terminal=True):
        self._rpc({"type": "end", "key": key, "reward": float(reward), "terminal": bool(terminal)})


class PickSteering:
    """Per-episode bookkeeping on the driver side: which pick each steered query belongs to, and ending picks."""

    def __init__(self, client, tag):
        self.client, self.tag = client, tag
        self.episode = None

    def start_episode(self, episode, env_seed):
        self.episode, self.env_seed = episode, env_seed
        self.seg, self.qidx, self.cur, self.last_was_pick = {}, {}, {}, {}

    def on_query(self, arm, is_pick, head64, wrist64, arm_state7):
        """Call before every policy query; returns the noise row for steered (pick) queries, else None."""
        if not is_pick:
            self.last_was_pick[arm] = False
            return None
        if not self.last_was_pick.get(arm):                 # a new pick of this arm begins
            if arm in self.cur:                             # the previous pick was never checked: a failure
                self.client.end(self.cur.pop(arm), 0.0)
            self.seg[arm] = self.seg.get(arm, 0) + 1
            self.qidx[arm] = 0
            self.cur[arm] = f"{self.tag}|{self.episode}|{self.env_seed}|{arm}|{self.seg[arm]}"
        self.last_was_pick[arm] = True
        w = self.client.act(self.cur[arm], head64, wrist64, arm_state7, 0 if arm == "left" else 1, self.qidx[arm])
        self.qidx[arm] += 1
        return w                                            # request["noise"] = w

    def on_grasp_check(self, arm, held):
        """Call when the simulator's grasp check reads this arm's pick."""
        if arm in self.cur:
            self.client.end(self.cur.pop(arm), 1.0 if held else 0.0)

    def end_episode(self):
        for arm in list(self.cur):                          # picks the episode ended on before their check
            self.client.end(self.cur.pop(arm), 0.0)
