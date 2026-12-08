#!/usr/bin/env python3
"""Run simulator episodes over a seed list with one kind of noise; one CSV row per episode.

    python environment/run_episodes.py --seed-list data/seeds/rb26.txt --noise-mode gauss --base-gauss 0 --out out.csv
    --backend module:Class plugs in a real simulator + VLA (default: the mock backend)
"""
import argparse
import csv
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.pick_env import NoiseSource, run_episode  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed-list", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", default="environment.mock_backend:MockBackend")
    p.add_argument("--noise-mode", choices=["none", "gauss", "fixed", "random", "agent"], default="gauss")
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--base-gauss", type=int, default=-1, help=">= 0: reproducible noise on all unsteered queries")
    p.add_argument("--agent-port", type=int, default=5620)
    p.add_argument("--eval", action="store_true", help="agent: deterministic policy, nothing is learned")
    p.add_argument("--tag", default="run")
    a = p.parse_args()
    mod, cls = a.backend.split(":")
    backend = getattr(importlib.import_module(mod), cls)()
    noise = NoiseSource(a.noise_mode, a.noise_seed, a.b, a.base_gauss, a.agent_port, explore=not a.eval, tag=a.tag)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = None
        for s in Path(a.seed_list).read_text().split():
            r = run_episode(backend, noise, int(s))
            w = w or csv.DictWriter(f, fieldnames=list(r))
            if f.tell() == 0:
                w.writeheader()
            w.writerow(r)
            f.flush()


if __name__ == "__main__":
    main()
