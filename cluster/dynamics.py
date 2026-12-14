"""Train-only seeded servo perturbations; leave the original Hard test unchanged."""
from dataclasses import replace

import numpy as np

from so101sim import PerturbConfig, SO101Env, make_expert


class RandomizedEnv(SO101Env):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base = self.perturb

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng([int(seed or 0), 7309])
        deadband = float(rng.uniform(0.1, 0.55)) if rng.random() < .5 else 0.
        latency = int(rng.random() < .5)
        self.perturb = replace(self.base, servo_deadband_deg=deadband, obs_latency_steps=latency)
        return super().reset(seed=seed, options=options)


def make_env(**kwargs):
    return RandomizedEnv(**kwargs)
