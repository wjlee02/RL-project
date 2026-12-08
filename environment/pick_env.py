"""The RL environment of the project: one pick of one arm, the action is the frozen VLA's initial noise.

  episode  one pick of one arm (3-4 VLA queries); one simulator episode holds two of them (drawer handle, object)
  state    head + wrist camera image (64x64), 7-d arm state, which arm, index of the query within the pick
  action   noise row w in [-b, b]^32, repeated over the 16-step action chunk (the flow sampler's start point)
  reward   1 if the pick is held (reward.py), 0 if missed or never read; terminal

`Backend` is what a simulator + VLA pair has to provide. The project's RoboTwin backend belongs to an unpublished
research codebase and is not included; mock_backend.py runs the same loop without a robot (a pipeline test).
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dsrl"))
from client import DSRLClient, PickSteering  # noqa: E402

HORIZON, NOISE_DIM, IMG = 16, 32, 64


@dataclass
class Query:
    """One upcoming call of the frozen VLA."""
    arm: str                 # "left" / "right"
    is_pick: bool            # only pick queries are steered
    head: np.ndarray         # (H, W, 3) uint8, the views the VLA receives
    wrist: np.ndarray
    state: np.ndarray        # (7,) 6 joints + gripper


class Backend:
    """Simulator + frozen VLA."""

    def reset(self, seed):
        raise NotImplementedError

    def query(self):
        """The next VLA call (Query), or None once the episode has run out of steps."""
        raise NotImplementedError

    def act(self, noise):
        """Answer the query: VLA chunk from this initial noise ((32,) row, (16, 32) array, or None = the VLA's own
        sampler), execute 10 of its 16 steps. Returns the grasp checks read meanwhile: [(arm, "handle"/"object", held)]."""
        raise NotImplementedError


def preprocess(img):
    """Camera image -> 64x64 uint8 (area averaging), the only preprocessing; the CNN scales it to [-0.5, 0.5]."""
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((IMG, IMG), Image.BOX), np.uint8)


class NoiseSource:
    """Which initial noise each VLA query gets. One class covers every condition of the experiments:

    mode    none    the VLA's own sampler everywhere
            gauss   default kind of noise on picks (16x32 i.i.d. N(0,1)), but reproducible      (baseline)
            fixed   one random row U[-b, b]^32 per episode on every pick query                  (steerability test)
            random  a new random row on every pick query
            agent   the SAC policy chooses the row (agent_server.py)                            (DSRL)
    base_gauss >= 0: all queries BEFORE / outside the picks get noise from an RNG seeded by (base_gauss, env seed), so
    every method reaches the pick from exactly the same state (simulator and VLA are deterministic given the noise).
    """

    def __init__(self, mode="gauss", noise_seed=0, b=1.0, base_gauss=-1, agent_port=5620, explore=True, tag="run"):
        self.mode, self.noise_seed, self.b, self.base_gauss = mode, noise_seed, b, base_gauss
        self.steer = PickSteering(DSRLClient(port=agent_port, explore=explore), tag) if mode == "agent" else None
        self.n_episodes = 0

    def start(self, env_seed):
        self.rng = np.random.default_rng([self.noise_seed, env_seed])
        self.base_rng = np.random.default_rng([self.base_gauss, env_seed, 7]) if self.base_gauss >= 0 else None
        self.row = self.rng.uniform(-self.b, self.b, NOISE_DIM).astype(np.float32)
        if self.steer:
            self.steer.start_episode(self.n_episodes, env_seed)
        self.n_episodes += 1

    def __call__(self, q):
        if self.mode == "none":
            return None
        if self.mode == "agent":
            w = self.steer.on_query(q.arm, q.is_pick, preprocess(q.head), preprocess(q.wrist), q.state)
            if w is not None:
                return w
        if not q.is_pick:
            return None if self.base_rng is None else self.base_rng.standard_normal((HORIZON, NOISE_DIM)).astype(np.float32)
        if self.mode == "gauss":
            return self.rng.standard_normal((HORIZON, NOISE_DIM)).astype(np.float32)
        if self.mode == "fixed":
            return self.row
        return self.rng.uniform(-self.b, self.b, NOISE_DIM).astype(np.float32)         # "random"

    def on_check(self, arm, held):
        if self.steer:
            self.steer.on_grasp_check(arm, held)                    # reward 1 / 0, terminal

    def end(self):
        if self.steer:
            self.steer.end_episode()                                # picks never read: reward 0, terminal


def run_episode(backend, noise, seed, stop_after=2):
    """One simulator episode from the home pose, cut once both arms' first picks have been read."""
    backend.reset(seed)
    noise.start(seed)
    first = {}
    while len(first) < stop_after:
        q = backend.query()
        if q is None:
            break
        for arm, kind, held in backend.act(noise(q)):
            first.setdefault(kind, bool(held))
            noise.on_check(arm, held)
    noise.end()
    return {"env_seed": seed, "handle_held": int(first.get("handle", False)), "object_held": int(first.get("object", False)),
            "handle_probed": int("handle" in first), "object_probed": int("object" in first)}
