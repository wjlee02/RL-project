#!/usr/bin/env python3
"""DSRL agent server: SAC over a frozen flow-matching VLA's initial noise, written from scratch.
Method: Wagenmaker et al., "Steering Your Diffusion Policy with Latent Space Reinforcement Learning"
(CoRL 2025, arXiv 2506.15799).

A simulator driver calls this server right before every steered policy query and puts the returned row
w (action_dim = 32, |w_i| <= b) into the policy request as the flow sampler's initial noise; the policy
server repeats it over the action chunk (DSRL's latent action). See client.py and
openpi_noise_server_patch.py for the two sides of that interface.

One RL episode = one pick of one arm: the pick's steered queries are the steps, and the pick ends when the
simulator's grasp check reads it (10 steps into the next motion): reward 1 if the object is held, else 0,
terminal. A pick that never gets checked (stalled) must be ended as a failure (reward 0, terminal) --
dropping it lets SAC push the noise to the box corners at no cost. The check is used only for the reward;
the agent sees camera images and the arm state.

Messages (pickle over TCP, length-prefixed):
    {"type": "act", "key": str, "obs": {...}, "explore": bool}   -> {"ok": True, "w": (32,) float32}
    {"type": "end", "key": str, "reward": float, "terminal": bool}  -> {"ok": True}
        terminal False = truncated: the pending step is dropped (use only for genuine truncation)
    {"type": "stats"}                                              -> {"ok": True, ...}
    {"type": "save"}                                               -> checkpoint now
obs = {"head": uint8 (64,64,3), "wrist": uint8 (64,64,3), "state": float (7,), "arm": 0/1, "qidx": int}

SAC: batch 256, actor lr 1e-4, critic lr 3e-4, tau 0.005, hidden 128 x 3, 10 critics (target = min of 2
random critics, REDQ-style), gradient steps per new transition = --utd (20), target entropy -dim/2,
tanh-squashed Gaussian actor scaled to b, conv encoder (4 x 32 filters) trained through the critic loss,
actor on detached features, random-shift augmentation (DrQ), discount --gamma 0.99.
"v3" stabilization used for the reported results: --stable-logp --grad-clip 10 --alpha-min 0.01.
Ablations: --no-obs (context-free). Evaluation only: --load-policy models/<name>.pt.

    python dsrl/agent_server.py --port 5620 --run-dir runs/<name> --stable-logp --grad-clip 10 --alpha-min 0.01
"""
import argparse
import copy
import json
import pickle
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 64
STATE_DIM = 7 + 2 + 1          # arm state, arm one-hot, query index within the pick (scaled)


# ---------------------------------------------------------------- wire format
def _recv_exact(s, n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("socket closed")
        b += c
    return b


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


def recv_obj(sock):
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    return _dec(pickle.loads(_recv_exact(sock, n)))


def send_obj(sock, obj):
    p = pickle.dumps(_enc(obj), protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(p)) + p)


# ---------------------------------------------------------------- networks
class Encoder(nn.Module):
    """(B, 6, 64, 64) uint8-scaled images -> 50-d feature (conv 4 x 32, as the paper's pixel SAC)."""

    def __init__(self, feat=50):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 6, IMG, IMG)).flatten(1).shape[1]
        self.fc = nn.Linear(n, feat)
        self.ln = nn.LayerNorm(feat)
        self.out_dim = feat

    def forward(self, img):
        h = self.conv(img / 255.0 - 0.5).flatten(1)
        return torch.tanh(self.ln(self.fc(h)))


def mlp(i, o, hidden, n_layers):
    layers, d = [], i
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, feat, act_dim, hidden, n_layers, b, stable_logp=False):
        super().__init__()
        self.net = mlp(feat + STATE_DIM, 2 * act_dim, hidden, n_layers)
        self.b = b
        self.stable_logp = stable_logp

    def forward(self, f, s, explore=True, with_logp=True):
        mu, log_std = self.net(torch.cat([f, s], -1)).chunk(2, -1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu) if explore else mu
        a = torch.tanh(u)
        if not with_logp:
            return a * self.b, None
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        if self.stable_logp:   # log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u)): finite at saturation
            logp = logp - (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1) - a.shape[-1] * np.log(self.b)
        else:                  # v1/v2 form: the 1e-6 floor gives +13.8 per saturated dim (12-06: s1 diverged)
            logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1) - a.shape[-1] * np.log(self.b)
        return a * self.b, logp


class Critics(nn.Module):
    def __init__(self, feat, act_dim, hidden, n_layers, n):
        super().__init__()
        self.qs = nn.ModuleList([mlp(feat + STATE_DIM + act_dim, 1, hidden, n_layers) for _ in range(n)])

    def forward(self, f, s, a):
        x = torch.cat([f, s, a], -1)
        return torch.cat([q(x) for q in self.qs], -1)          # (B, n)


def random_shift(img, pad=4):
    """DrQ augmentation: pad by replication and crop back at a random offset, per sample."""
    n, c, h, w = img.shape
    x = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=img.device)[:h]
    ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base = torch.cat([ar, ar.transpose(1, 0)], 2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=img.device, dtype=img.dtype) * (2.0 / (h + 2 * pad))
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


# ---------------------------------------------------------------- replay
class Replay:
    def __init__(self, cap, act_dim):
        self.cap, self.n, self.i = cap, 0, 0
        self.img = np.zeros((cap, 6, IMG, IMG), np.uint8)
        self.img2 = np.zeros((cap, 6, IMG, IMG), np.uint8)
        self.s = np.zeros((cap, STATE_DIM), np.float32)
        self.s2 = np.zeros((cap, STATE_DIM), np.float32)
        self.a = np.zeros((cap, act_dim), np.float32)
        self.r = np.zeros((cap,), np.float32)
        self.d = np.zeros((cap,), np.float32)

    def add(self, o, a, r, o2, d):
        j = self.i
        self.img[j], self.s[j], self.a[j], self.r[j] = o[0], o[1], a, r
        self.img2[j], self.s2[j], self.d[j] = o2[0], o2[1], d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs, dev):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x: torch.as_tensor(x[idx], device=dev)
        return (t(self.img).float(), t(self.s), t(self.a), t(self.r), t(self.img2).float(), t(self.s2), t(self.d))

    def save(self, path):
        np.savez_compressed(path, n=self.n, i=self.i, img=self.img[:self.n], img2=self.img2[:self.n], s=self.s[:self.n],
                            s2=self.s2[:self.n], a=self.a[:self.n], r=self.r[:self.n], d=self.d[:self.n])

    def load(self, path):
        z = np.load(path)
        n = int(z["n"])
        for k in ("img", "img2", "s", "s2", "a", "r", "d"):
            getattr(self, k)[:n] = z[k]
        self.n, self.i = n, int(z["i"]) % self.cap


NO_OBS = False      # --no-obs: images and state are zeroed (context-free ablation: one best row for every scene)


def obs_arrays(obs):
    if NO_OBS:
        return np.zeros((6, IMG, IMG), np.uint8), np.zeros(STATE_DIM, np.float32)
    img = np.concatenate([np.asarray(obs["head"], np.uint8), np.asarray(obs["wrist"], np.uint8)], -1)
    img = np.transpose(img, (2, 0, 1)).copy()                         # (6, 64, 64)
    arm = np.zeros(2, np.float32)
    arm[int(obs["arm"])] = 1.0
    s = np.concatenate([np.asarray(obs["state"], np.float32), arm,
                        np.array([min(int(obs["qidx"]), 10) / 10.0], np.float32)])
    return img, s


# ---------------------------------------------------------------- agent
class SAC:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.enc = Encoder().to(dev)
        self.critics = Critics(self.enc.out_dim, a.act_dim, a.hidden, a.layers, a.n_critics).to(dev)
        self.enc_t, self.critics_t = copy.deepcopy(self.enc), copy.deepcopy(self.critics)
        self.actor = Actor(self.enc.out_dim, a.act_dim, a.hidden, a.layers, a.b, stable_logp=a.stable_logp).to(dev)
        self.log_alpha = torch.tensor(np.log(a.init_alpha), device=dev, requires_grad=True)
        self.target_entropy = -a.act_dim / 2.0
        self.opt_c = torch.optim.Adam(list(self.enc.parameters()) + list(self.critics.parameters()), lr=a.critic_lr)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=a.actor_lr)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=a.actor_lr)
        self.updates = 0
        self.sync_cpu()

    def sync_cpu(self):
        """Acting copy on the CPU, so driver requests never wait for a training step."""
        self.enc_cpu = copy.deepcopy(self.enc).cpu().eval()
        self.actor_cpu = copy.deepcopy(self.actor).cpu().eval()

    @torch.no_grad()
    def act(self, img, s, explore):
        f = self.enc_cpu(torch.as_tensor(img[None]).float())
        w, _ = self.actor_cpu(f, torch.as_tensor(s[None]), explore=explore, with_logp=False)
        return w[0].numpy().astype(np.float32)

    def update(self, rb):
        a = self.a
        img, s, act, r, img2, s2, d = rb.sample(a.batch, self.dev)
        img, img2 = random_shift(img), random_shift(img2)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            f2 = self.enc(img2)
            a2, logp2 = self.actor(f2, s2)
            q2 = self.critics_t(self.enc_t(img2), s2, a2)
            pick = torch.randperm(a.n_critics, device=self.dev)[:2]
            q2 = q2[:, pick].min(-1).values - alpha * logp2
            y = r + a.gamma * (1.0 - d) * q2
        f = self.enc(img)
        q = self.critics(f, s, act)
        loss_c = F.mse_loss(q, y[:, None].expand_as(q))
        self.opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        if a.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.critics.parameters()), a.grad_clip)
        self.opt_c.step()

        fd = f.detach()
        pa, logp = self.actor(fd, s)
        qa = self.critics(fd, s, pa).mean(-1)
        loss_a = (alpha * logp - qa).mean()
        self.opt_a.zero_grad(set_to_none=True)
        loss_a.backward()
        if a.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), a.grad_clip)
        self.opt_a.step()
        loss_al = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_al.zero_grad(set_to_none=True)
        loss_al.backward()
        self.opt_al.step()
        if a.alpha_min > 0:
            with torch.no_grad():
                self.log_alpha.clamp_(min=float(np.log(a.alpha_min)))

        with torch.no_grad():
            for net, tgt in ((self.enc, self.enc_t), (self.critics, self.critics_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - a.tau).add_(a.tau * p)
        self.updates += 1
        if self.updates % a.sync_every == 0:
            self.sync_cpu()
        return dict(loss_c=float(loss_c), loss_a=float(loss_a), alpha=float(alpha), q=float(q.mean()),
                    logp=float(logp.mean()))

    def state_dict(self):
        return {"enc": self.enc.state_dict(), "critics": self.critics.state_dict(), "enc_t": self.enc_t.state_dict(),
                "critics_t": self.critics_t.state_dict(), "actor": self.actor.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(), "opt_c": self.opt_c.state_dict(),
                "opt_a": self.opt_a.state_dict(), "opt_al": self.opt_al.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        for k in ("enc", "critics", "enc_t", "critics_t", "actor"):
            getattr(self, k).load_state_dict(sd[k])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"].to(self.dev))
        for k in ("opt_c", "opt_a", "opt_al"):
            getattr(self, k).load_state_dict(sd[k])
        self.updates = int(sd["updates"])
        self.sync_cpu()


class Server:
    def __init__(self, a):
        self.a = a
        self.run = Path(a.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.agent = SAC(a, self.dev)
        self.rb = Replay(a.buffer, a.act_dim)
        self.lock = threading.Lock()          # buffer + pending + counters
        self.pending = {}                     # key -> (img, s, w)
        self.n_trans = 0
        self.n_eps = 0
        self.n_explore_eps = 0
        self.recent = []                      # last pick-episode rewards (explore)
        self.t0 = time.time()
        if a.load_policy:
            sd = torch.load(a.load_policy, map_location=self.dev, weights_only=False)
            self.agent.actor.load_state_dict(sd["actor"])
            self.agent.enc.load_state_dict(sd["enc"])
            self.agent.sync_cpu()
            self.eval_only = True
            print(f"[DSRL] eval-only: loaded {a.load_policy} (trained on {sd.get('n_trans')} transitions)", flush=True)
        else:
            self.eval_only = False
        if a.resume and (self.run / "ckpt.pt").exists():
            sd = torch.load(self.run / "ckpt.pt", map_location=self.dev, weights_only=False)
            self.agent.load_state_dict(sd["agent"])
            self.n_trans, self.n_eps = sd["n_trans"], sd["n_eps"]
            self.rb.load(self.run / "replay.npz")
            print(f"[DSRL] resumed: {self.n_trans} transitions, {self.agent.updates} updates", flush=True)
        (self.run / "config.json").write_text(json.dumps(vars(a), indent=1))
        self.f_eps = open(self.run / "episodes.jsonl", "a")
        self.f_train = open(self.run / "train.jsonl", "a")

    # -- requests
    def on_act(self, req):
        img, s = obs_arrays(req["obs"])
        explore = bool(req.get("explore", True)) and not self.eval_only
        if explore and self.n_trans < self.a.warmup:
            w = np.random.uniform(-self.a.b, self.a.b, self.a.act_dim).astype(np.float32)   # warmup: uniform rows
        else:
            w = self.agent.act(img, s, explore)
        key = req["key"]
        with self.lock:
            prev = self.pending.get(key)
            if prev is not None and prev[3]:                       # the previous step of this pick -> transition
                self.rb.add((prev[0], prev[1]), prev[2], 0.0, (img, s), 0.0)
                self.n_trans += 1
            self.pending[key] = (img, s, w, explore, prev[4] + 1 if prev else 1)
        return {"ok": True, "w": w}

    def on_end(self, req):
        key, r, term = req["key"], float(req.get("reward", 0.0)), bool(req.get("terminal", True))
        with self.lock:
            prev = self.pending.pop(key, None)
            if prev is None:
                return {"ok": True, "note": "no pending step"}
            img, s, w, explore, n_steps = prev
            if term and explore:
                self.rb.add((img, s), w, r, (img, s), 1.0)
                self.n_trans += 1
            if term:
                self.n_eps += 1
                if explore:
                    self.n_explore_eps += 1
                    self.recent = (self.recent + [r])[-100:]
            rec = {"t": round(time.time() - self.t0, 1), "key": key, "reward": r, "terminal": term,
                   "explore": explore, "steps": n_steps, "n_trans": self.n_trans, "updates": self.agent.updates,
                   **{k: req[k] for k in ("task", "arm", "plan", "seed", "reason") if k in req}}
            self.f_eps.write(json.dumps(rec) + "\n")
            self.f_eps.flush()
        return {"ok": True}

    def on_stats(self):
        with self.lock:
            return {"ok": True, "n_trans": self.n_trans, "n_eps": self.n_eps, "updates": self.agent.updates,
                    "recent_success": float(np.mean(self.recent)) if self.recent else None,
                    "pending": len(self.pending), "buffer": self.rb.n}

    # -- training thread: keep updates ~= utd * transitions once past warmup
    def train_loop(self):
        last_save, last_log = 0, time.time()
        while True:
            with self.lock:
                n, ready = self.n_trans, self.rb.n >= max(self.a.warmup, self.a.batch)
            target = (n - self.a.warmup) * self.a.utd
            if not ready or self.agent.updates >= target:
                time.sleep(0.2)
                continue
            with self.lock:
                stats = self.agent.update(self.rb)
            if time.time() - last_log > 30:
                self.f_train.write(json.dumps({"t": round(time.time() - self.t0, 1), "updates": self.agent.updates,
                                               "n_trans": n, **stats}) + "\n")
                self.f_train.flush()
                last_log = time.time()
            if n - last_save >= self.a.save_every:
                self.save()
                last_save = n

    def save(self):
        with self.lock:
            sd = {"agent": self.agent.state_dict(), "n_trans": self.n_trans, "n_eps": self.n_eps}
            torch.save(sd, self.run / "ckpt.pt.tmp")
            self.rb.save(self.run / "replay.tmp.npz")
        (self.run / "ckpt.pt.tmp").replace(self.run / "ckpt.pt")
        (self.run / "replay.tmp.npz").replace(self.run / "replay.npz")
        if self.eval_only:
            return
        torch.save({"actor": self.agent.actor.state_dict(), "enc": self.agent.enc.state_dict(),
                    "n_trans": self.n_trans, "config": vars(self.a)},
                   self.run / f"policy_{self.n_trans:06d}.pt")
        print(f"[DSRL] saved at {self.n_trans} transitions / {self.agent.updates} updates", flush=True)

    def handle(self, conn, addr):
        try:
            while True:
                req = recv_obj(conn)
                t = req.get("type")
                try:
                    if t == "save":
                        self.save()
                        out = {"ok": True}
                    else:
                        out = (self.on_act(req) if t == "act" else self.on_end(req) if t == "end"
                               else self.on_stats() if t == "stats" else {"ok": False, "err": f"bad type {t}"})
                except Exception as exc:
                    out = {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
                send_obj(conn, out)
        except Exception:
            pass
        finally:
            conn.close()

    def serve(self):
        if not self.eval_only:
            threading.Thread(target=self.train_loop, daemon=True).start()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.a.port))
        srv.listen(64)
        print(f"[DSRL] listening on 127.0.0.1:{self.a.port} (device {self.dev}, run {self.run})", flush=True)
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=self.handle, args=(conn, addr), daemon=True).start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5620)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--act-dim", type=int, default=32)
    p.add_argument("--b", type=float, default=1.0, help="noise box bound (paper: 1 Libero, 2 Aloha)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--n-critics", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--init-alpha", type=float, default=0.1)
    p.add_argument("--utd", type=int, default=20, help="gradient steps per new transition (paper: 20)")
    p.add_argument("--warmup", type=int, default=200, help="uniform-random rows until this many transitions")
    p.add_argument("--buffer", type=int, default=50000)
    p.add_argument("--sync-every", type=int, default=50, help="copy the actor to the acting CPU copy every N updates")
    p.add_argument("--save-every", type=int, default=250, help="checkpoint every N transitions")
    p.add_argument("--load-policy", default="", help="evaluation only: serve this policy_*.pt deterministically, no training")
    p.add_argument("--no-obs", action="store_true", help="ablation: the agent sees zeros instead of images/state")
    p.add_argument("--stable-logp", action="store_true", help="v3: numerically stable tanh log-prob")
    p.add_argument("--grad-clip", type=float, default=0.0, help="v3: clip actor/critic grad norm (0 = off)")
    p.add_argument("--alpha-min", type=float, default=0.0, help="v3: floor on the entropy coefficient (0 = off)")
    a = p.parse_args()
    global NO_OBS
    NO_OBS = bool(a.no_obs)
    Server(a).serve()


if __name__ == "__main__":
    main()
