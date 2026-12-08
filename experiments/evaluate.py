#!/usr/bin/env python3
"""Evaluation over a fixed seed list, every method from the same pick start state (--base-gauss 0).

    --policy models/sac_v3_seed0.pt   a trained policy, deterministic
    --suite default                   the VLA's default noise, 3 reproducible draws          (baseline)
    --suite rows                      one random row per episode, 6 different rows, plus a repeat of the first one
                                      (steerability test + determinism check)

    python experiments/evaluate.py --policy models/sac_v3_seed0.pt --seeds data/seeds/rb26.txt --name v3_seed0
Output: runs/eval/<name>/<condition>.csv and the first-attempt held rates on stdout. With the default mock backend
this only tests the pipeline; the project's own outcomes are in data/episode_outcomes.csv.
"""
import argparse
import csv
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ROOT, start_agent  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--policy", default="")
    p.add_argument("--suite", choices=["default", "rows"], default="default")
    p.add_argument("--seeds", default=str(ROOT / "data/seeds/rb26.txt"))
    p.add_argument("--backend", default="environment.mock_backend:MockBackend")
    p.add_argument("--agent-port", type=int, default=5640)
    p.add_argument("--no-obs", action="store_true", help="for the context-free policy")
    a = p.parse_args()
    out = ROOT / "runs/eval" / a.name
    out.mkdir(parents=True, exist_ok=True)
    agent = None
    if a.policy:
        agent = start_agent(a.agent_port, out / "agent", ["--load-policy", str(Path(a.policy).resolve())] + (["--no-obs"] if a.no_obs else []),
                            out / "agent.log")
        conds = {"policy": ["--noise-mode", "agent", "--eval", "--agent-port", str(a.agent_port)]}
    elif a.suite == "default":
        conds = {f"gauss_s{k}": ["--noise-mode", "gauss", "--noise-seed", str(k)] for k in range(3)}
    else:
        conds = {f"row_s{k}": ["--noise-mode", "fixed", "--noise-seed", str(k)] for k in range(6)}
        conds["row_s0_repeat"] = conds["row_s0"]
    try:
        procs = [subprocess.Popen([sys.executable, str(ROOT / "environment/run_episodes.py"), "--seed-list", a.seeds, "--out", str(out / f"{c}.csv"),
                                   "--backend", a.backend, "--base-gauss", "0", "--tag", f"{a.name}_{c}", *flags]) for c, flags in conds.items()]
        if any([q.wait() for q in procs]):
            raise SystemExit("an evaluation process failed")
    finally:
        if agent is not None:
            os.killpg(agent.pid, signal.SIGTERM)
    for c in conds:
        rows = list(csv.DictReader(open(out / f"{c}.csv")))
        print(f"{c:14s} " + "  ".join(f"{k} {sum(int(r[k + '_held']) for r in rows) / len(rows):.2f}" for k in ("handle", "object")) + f"  ({len(rows)} seeds)")


if __name__ == "__main__":
    main()
