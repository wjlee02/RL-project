#!/usr/bin/env python3
"""The policy-server side of DSRL: feed an externally chosen initial noise to an openpi flow-matching policy.

openpi's `Policy.infer(obs, noise=...)` already accepts the initial noise of the flow sampler
(https://github.com/Physical-Intelligence/openpi). A policy server only has to take an optional "noise"
entry out of each request and pass it on. DSRL sends ONE row of action_dim values; it is repeated over the
action horizon. Requests without "noise" behave exactly as before (the sampler draws N(0, I) itself).

Usage inside any request handler:
    actions = infer_with_noise(policy, request, horizon=cfg.model.action_horizon, action_dim=cfg.model.action_dim)
"""
import numpy as np


def full_noise(row_or_chunk, horizon, action_dim):
    """(action_dim,) row -> (horizon, action_dim) by repetition; a (horizon, action_dim) chunk passes through."""
    nz = np.asarray(row_or_chunk, dtype=np.float32)
    if nz.ndim == 1:
        nz = np.repeat(nz[None, :], horizon, axis=0)
    if nz.shape != (horizon, action_dim):
        raise ValueError(f"noise shape {nz.shape} != {(horizon, action_dim)}")
    return nz


def infer_with_noise(policy, request, horizon, action_dim):
    request = dict(request)
    noise = request.pop("noise", None)
    out = policy.infer(request, noise=None if noise is None else full_noise(noise, horizon, action_dim))
    return np.asarray(out["actions"], dtype=np.float32)
