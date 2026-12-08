#!/usr/bin/env python3
"""One SAC training run: the agent server + N simulator processes that feed it asynchronously (online RL).

Simulators take fresh blocks of training seeds (101000 + 100000 x RL seed + ...), never the 50 evaluation seeds, and are
restarted after every block. The run stops at --transitions. Resumable: rerun with the same --name.

    python experiments/train.py --name demo --transitions 600 --sims 4                              # mock backend
    python experiments/train.py --config experiments/configs/v3_s0.json --backend mypkg.sim:Backend  # a project run
Output: runs/<name>/agent/{policy_*.pt, ckpt.pt, episodes.jsonl, train.jsonl}, runs/<name>/run.log
"""
import argparse
import json
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_KEYS = ("seed", "b", "utd", "hidden", "layers", "n_critics", "batch", "actor_lr", "critic_lr", "gamma", "tau",
              "init_alpha", "warmup", "buffer", "grad_clip", "alpha_min")


def rpc(port, kind):
    with socket.create_connection(("127.0.0.1", port), timeout=600) as s:
        p = pickle.dumps({"type": kind})
        s.sendall(struct.pack("!Q", len(p)) + p)
        f = s.makefile("rb")
        (n,) = struct.unpack("!Q", f.read(8))
        return pickle.loads(f.read(n))


def agent_flags(cfg):
    out = []
    for k in AGENT_KEYS:
        if cfg.get(k) is not None:
            out += [f"--{k.replace('_', '-')}", str(cfg[k])]
    return out + [f"--{k.replace('_', '-')}" for k in ("stable_logp", "no_obs") if cfg.get(k)]


def start_agent(port, run_dir, flags, log):
    """Start dsrl/agent_server.py and wait until it listens."""
    offset = log.stat().st_size if log.exists() else 0
    proc = subprocess.Popen([sys.executable, str(ROOT / "dsrl/agent_server.py"), "--port", str(port), "--run-dir",
                             str(run_dir), *flags], stdout=open(log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        if b"listening" in log.read_bytes()[offset:]:
            return proc
        if proc.poll() is not None:
            raise SystemExit(f"agent server died, see {log}")
        time.sleep(1)
    raise SystemExit("agent server did not start")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="")
    p.add_argument("--config", default="", help="experiments/configs/*.json; default: the v3 settings, RL seed 0")
    p.add_argument("--backend", default="environment.mock_backend:MockBackend")
    p.add_argument("--transitions", type=int, default=6000)
    p.add_argument("--sims", type=int, default=10)
    p.add_argument("--agent-port", type=int, default=5620)
    p.add_argument("--seeds-per-sim", type=int, default=20)
    p.add_argument("--poll", type=float, default=10.0)
    a = p.parse_args()
    cfg_path = Path(a.config) if a.config else ROOT / "experiments/configs/v3_s0.json"
    cfg = json.loads(cfg_path.read_text())
    name = a.name or cfg_path.stem
    run = ROOT / "runs" / name
    (run / "sims").mkdir(parents=True, exist_ok=True)

    def say(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(run / "run.log", "a") as f:
            f.write(line + "\n")

    resume = ["--resume"] if (run / "agent/ckpt.pt").exists() else []
    agent = start_agent(a.agent_port, run / "agent", agent_flags(cfg) + resume, run / "agent.log")
    used = [int(q.stem[1:]) for q in (run / "sims").glob("c*.txt")]
    chunk, base = (max(used) + 1 if used else 0), 101000 + 100000 * int(cfg.get("seed", 0))

    def start_sim():
        nonlocal chunk
        lst = run / "sims" / f"c{chunk:05d}.txt"
        first = base + chunk * a.seeds_per_sim
        lst.write_text("\n".join(map(str, range(first, first + a.seeds_per_sim))) + "\n")
        cmd = [sys.executable, str(ROOT / "environment/run_episodes.py"), "--seed-list", str(lst), "--out", str(lst.with_suffix(".csv")),
               "--backend", a.backend, "--noise-mode", "agent", "--agent-port", str(a.agent_port), "--tag", f"{name}_c{chunk:05d}"]
        chunk += 1
        return subprocess.Popen(cmd, stdout=open(lst.with_suffix(".log"), "ab"), stderr=subprocess.STDOUT, start_new_session=True)

    sims = [start_sim() for _ in range(a.sims)]
    say(f"{name}: {cfg_path.name}, {a.sims} simulators, target {a.transitions} transitions")
    try:
        while True:
            time.sleep(a.poll)
            if agent.poll() is not None:
                say("agent server is gone, stopping")
                break
            st = rpc(a.agent_port, "stats")
            sims = [q if q.poll() is None else start_sim() for q in sims]
            say(f"transitions {st['n_trans']}  picks {st['n_eps']}  updates {st['updates']}  recent success {st['recent_success']}")
            if st["n_trans"] >= a.transitions:
                break
    finally:
        for q in sims:
            if q.poll() is None:
                os.killpg(q.pid, signal.SIGTERM)
        if agent.poll() is None:
            rpc(a.agent_port, "save")
            os.killpg(agent.pid, signal.SIGTERM)
        say("done")


if __name__ == "__main__":
    main()
