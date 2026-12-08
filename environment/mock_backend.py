"""A stand-in for the robot simulator + VLA, to run the whole pipeline (agent server, environment, experiments) anywhere.

NOT a robot simulation and not a result of the project. Each pick has a hidden context (left/right, visible in the
head image and the arm state); it is held if the last noise row of the pick pushes 8 of its 32 dims the right way.
"""
import time

import numpy as np

from environment.pick_env import Backend, NOISE_DIM, Query


class MockBackend(Backend):
    THRESHOLD = {"handle": 0.2, "object": 0.0}

    def __init__(self, seconds_per_query=0.02):
        self.dt = seconds_per_query

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.vla_rng = np.random.default_rng([seed, 1])
        self.ctx = {arm: self.rng.choice([-1.0, 1.0]) for arm in ("left", "right")}
        self.plan = [(arm, kind, step) for arm, kind in (("left", "handle"), ("right", "object"))
                     for step in ("move", "pick", "pick", "pick_last")]

    def query(self):
        if not self.plan:
            return None
        arm, kind, step = self.plan[0]
        c = self.ctx[arm]
        head = np.zeros((240, 320, 3), np.uint8)
        head[80:160, (20 if c < 0 else 180):(140 if c < 0 else 300)] = 255
        state = self.rng.normal(0, 0.1, 7).astype(np.float32)
        state[0] = c * 0.7
        return Query(arm, step != "move", head, self.rng.integers(0, 50, (240, 320, 3), dtype=np.uint8), state)

    def act(self, noise):
        time.sleep(self.dt)
        arm, kind, step = self.plan.pop(0)
        w = self.vla_rng.standard_normal(NOISE_DIM) if noise is None else np.atleast_2d(noise).mean(0)
        if step != "pick_last":
            return []
        return [(arm, kind, bool(self.ctx[arm] * np.mean(w[:8]) > self.THRESHOLD[kind]))]
