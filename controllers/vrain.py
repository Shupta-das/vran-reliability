"""Baseline: vrAIn's CPU policy (Ayala-Romero et al., MobiCom 2019), with the settings given in the paper.

vrAIn's authors released their data but not their code, so this is our re-implementation of the CPU part.

From the paper
  * one learner for all base stations on the server: an ACTOR network maps what it sees to a CPU split, a CRITIC
    network estimates how good a split is (deep deterministic policy gradient, DDPG);
  * both networks: 5 hidden layers with 20, 40, 80, 40, 10 neurons (ReLU); Adam, learning rate 0.001, MSE loss;
  * the actor ends in a soft-max over (unused CPU, base station 1, ..., base station 4), so the split always fits
    the budget;
  * reward = sum over base stations of  J - M * decoding errors - lambda * CPU share,  with M = 2, lambda = 0.25;
  * pre-trained on lab data, then trained online every period on the most recent samples;
  * exploration: with probability 0.995^n (n = period number) random noise is added to the actor's output.
Our choices (not given in the paper)
  * J = rate ratio capped at 1 (the paper uses a buffer-based quality score that the public data cannot rebuild);
  * the input is the MCS, transmit power and traffic load of each base station (the paper's autoencoder needs raw
    signal traces that the dataset does not have);
  * batch: the paper does not give it. With the 64 most recent periods the online updates made the policy drift
    (failures kept rising). On calibration traffic we tried 64, 256, 1024 and 4096 periods; results stopped
    improving at 1024, so we use the 1024 most recent periods;
  * exploration noise is Gaussian with standard deviation 0.15;
  * lab data for pre-training = random groups of 4 training rows whose CPU shares fit the budget.
"""
import numpy as np
import torch
from torch import nn

from simulator.dataset import CONTEXT

from .sharing import MAX_UNITS, MIN_UNITS, UNIT

torch.set_num_threads(1)

M_ERRORS, LAMBDA = 2.0, 0.25      # paper values
BATCH, NOISE = 1024, 0.15         # our choices (see docstring)


def reward(ratio, bler, share):
    """Reward of one base station in one period (paper's form)."""
    return min(ratio, 1.0) - M_ERRORS * bler - LAMBDA * share


def _layers(n_in, n_out):
    layers, last = [], n_in
    for h in (20, 40, 80, 40, 10):
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    return nn.Sequential(*layers, nn.Linear(last, n_out))


class Networks(nn.Module):
    def __init__(self, n_bs):
        super().__init__()
        self.actor = _layers(3 * n_bs, n_bs + 1)               # -> soft-max over (unused, BS1..BSn)
        self.critic = _layers(3 * n_bs + n_bs + 1, 1)          # (inputs, split) -> expected reward

    def split(self, y):
        return torch.softmax(self.actor(y), dim=-1)

    def value(self, y, split):
        return self.critic(torch.cat([y, split], dim=-1)).squeeze(-1)


def _train(net, y, f, r, seed, epochs):
    """Pre-training: first fit the critic to the lab rewards, then move the actor towards the critic's best split."""
    torch.manual_seed(seed)
    opt_c = torch.optim.Adam(net.critic.parameters(), lr=1e-3)
    opt_a = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(r), generator=g).split(256):
            loss = ((net.value(y[idx], f[idx]) - r[idx]) ** 2).mean()
            opt_c.zero_grad(); loss.backward(); opt_c.step()
    for _ in range(epochs):
        for idx in torch.randperm(len(r), generator=g).split(256):
            loss = -net.value(y[idx], net.split(y[idx])).mean()
            opt_a.zero_grad(); loss.backward(); opt_a.step()


def pretrain(train_rows, scale, n_bs, budget_cores, seed, n_samples=60000, epochs=60):
    """Builds lab samples from the training rows and pre-trains the networks."""
    rng = np.random.default_rng(seed)
    ctx = scale(train_rows[CONTEXT].to_numpy(float))
    rew = np.array([reward(a, b, c) for a, b, c in zip(train_rows.ratio_raw, train_rows.bler, train_rows.cpu)])
    cpu = train_rows.cpu.to_numpy()
    idx = rng.integers(0, len(train_rows), size=(3 * n_samples, n_bs))
    idx = idx[cpu[idx].sum(1) <= budget_cores + 1e-9][:n_samples]          # groups that fit the budget
    y = torch.tensor(ctx[idx].reshape(len(idx), -1), dtype=torch.float32)
    f = torch.tensor(np.column_stack([1 - cpu[idx].sum(1) / budget_cores, cpu[idx] / budget_cores]),
                     dtype=torch.float32)
    r = torch.tensor(rew[idx].sum(1), dtype=torch.float32)
    torch.manual_seed(seed)
    net = Networks(n_bs)
    _train(net, y, f, r, seed, epochs)
    return net


class Vrain:
    def __init__(self, net, scale, xs, budget_cores, seed):
        self.net, self.scale, self.xs, self.budget = net, scale, xs, budget_cores
        self.opt_c = torch.optim.Adam(net.critic.parameters(), lr=1e-3)
        self.opt_a = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.memory = []                                       # (inputs, split, reward) of past periods

    def _inputs(self, sids):
        return np.concatenate([self.scale(self.xs[s][None, :])[0] for s in sids]).astype(np.float32)

    def allocate(self, sids):
        """Returns (asked, given) CPU shares; for vrAIn both are the same (its split always fits the budget)."""
        y = self._inputs(sids)
        with torch.no_grad():
            frac = self.net.split(torch.from_numpy(y)[None, :])[0, 1:].numpy()
        share = np.minimum(1.0, frac * self.budget)
        if self.rng.random() < 0.995 ** self.n:                # exploration (paper)
            share = share + self.rng.normal(0.0, NOISE, len(share))
        self.n += 1
        units = np.clip(np.ceil(np.clip(share, 0, 1) / UNIT - 1e-9), MIN_UNITS, MAX_UNITS).astype(int)
        while units.sum() * UNIT > self.budget + 1e-9:          # keep inside the budget
            units[np.argmax(units)] -= 1
        self._last_y = y
        return units * UNIT, units * UNIT

    def learn(self, sids, asked, given, results):
        """results: list of (rate ratio, decoding errors, failed?) per base station.
        One online training step on the most recent BATCH periods."""
        f = given / self.budget
        r = sum(reward(ratio, bler, g) for (ratio, bler, _), g in zip(results, given))
        self.memory.append((self._last_y, np.r_[1 - f.sum(), f].astype(np.float32), r))
        batch = self.memory[-BATCH:]
        y = torch.from_numpy(np.array([b[0] for b in batch]))
        s = torch.from_numpy(np.array([b[1] for b in batch]))
        rr = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        loss_c = ((self.net.value(y, s) - rr) ** 2).mean()
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()
        loss_a = -self.net.value(y, self.net.split(y)).mean()
        self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()
