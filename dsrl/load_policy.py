#!/usr/bin/env python3
"""Load a trained DSRL noise policy and compute the initial-noise row for one observation (no server).

    from dsrl.load_policy import NoisePolicy
    pol = NoisePolicy("models/sac_v3_seed0.pt")
    w = pol(head_rgb, wrist_rgb, arm_state7, arm=0, qidx=0)   # (32,) float32 in [-1, 1]
    # -> send w as the flow-matching initial noise of this policy query (repeated over the chunk)

Images: any HxWx3 uint8 RGB (resized to 64x64 here), the same camera views the VLA receives.
arm_state7: the arm's 6 joint positions + gripper; arm: 0 = left, 1 = right; qidx: index of this query
within the current pick (0, 1, 2, ...).

    python dsrl/load_policy.py models/sac_v3_seed0.pt      # smoke test on random inputs
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_server as A  # noqa: E402


class NoisePolicy:
    def __init__(self, path, device="cpu"):
        sd = torch.load(path, map_location=device, weights_only=False)
        cfg = sd.get("config", {})
        self.enc = A.Encoder().to(device).eval()
        self.actor = A.Actor(self.enc.out_dim, cfg.get("act_dim", 32), cfg.get("hidden", 128), cfg.get("layers", 3),
                             cfg.get("b", 1.0)).to(device).eval()
        self.enc.load_state_dict(sd["enc"])
        self.actor.load_state_dict(sd["actor"])
        A.NO_OBS = bool(cfg.get("no_obs", False))      # the context-free ablation ignores its inputs
        self.device = device
        self.info = {"run": sd.get("run"), "trained_transitions": sd.get("n_trans"), **cfg}

    @staticmethod
    def _small(img):                    # area averaging, as in training
        return np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((64, 64), Image.BOX), np.uint8)

    @torch.no_grad()
    def __call__(self, head_rgb, wrist_rgb, arm_state7, arm=0, qidx=0, explore=False):
        img, s = A.obs_arrays({"head": self._small(head_rgb), "wrist": self._small(wrist_rgb),
                               "state": np.asarray(arm_state7, np.float32), "arm": int(arm), "qidx": int(qidx)})
        f = self.enc(torch.as_tensor(img[None], device=self.device).float())
        w, _ = self.actor(f, torch.as_tensor(s[None], device=self.device), explore=explore, with_logp=False)
        return w[0].cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    pol = NoisePolicy(sys.argv[1] if len(sys.argv) > 1 else "models/sac_v3_seed0.pt")
    rng = np.random.default_rng(0)
    w = pol(rng.integers(0, 255, (240, 320, 3)), rng.integers(0, 255, (240, 320, 3)), rng.normal(0, 0.3, 7))
    print("policy:", pol.info)
    print("noise row:", np.round(w, 3), "| shape", w.shape, "| max |w|", float(np.abs(w).max()))
