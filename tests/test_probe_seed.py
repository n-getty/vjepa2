"""Probe seed resolution: env beats config, config beats nothing.

Regression: "3-seed" results could be three runs of seed 0:
`eval.py` read the seed only from `VJEPA_PROBE_SEED`, the launchers never
exported it, and the YAML `seed:` key was read by nothing at all. The failure
was silent -- three runs, three folders, three slightly different numbers from
dataloader nondeterminism, reported as a seed spread.

These tests pin the resolution order so that cannot regress. The subprocess
tests exist because the env-var branch is decided at import time.
"""

import subprocess
import sys
import textwrap

import pytest

_PRELUDE = "import sys; sys.path.insert(0, '.')\nimport src.utils.probe_seed as ps\n"


def _run(code, env_seed=None):
    import os

    env = dict(os.environ)
    env.pop("VJEPA_PROBE_SEED", None)
    if env_seed is not None:
        env["VJEPA_PROBE_SEED"] = str(env_seed)
    r = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(code)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    assert r.returncode == 0, f"subprocess failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout.strip()


def test_defaults_to_zero_with_no_env_and_no_config():
    assert _run("print(ps.probe_seed(), ps.seed_from_env())") == "0 False"


def test_env_var_is_picked_up():
    assert _run("print(ps.probe_seed(), ps.seed_from_env())", env_seed=7) == "7 True"


def test_config_seed_applies_when_env_absent():
    assert _run("ps.set_probe_seed(3, 'config'); print(ps.probe_seed())") == "3"


def test_env_wins_over_config():
    """The launcher is authoritative: it is what varies per job in a sweep.

    If config silently won, a sweep exporting VJEPA_PROBE_SEED per job but
    reusing one config file would collapse back to a single seed -- the exact
    bug this module exists to prevent.
    """
    assert _run("print(ps.set_probe_seed(3, 'config'), ps.probe_seed())", env_seed=7) == "7 7"


def test_none_is_a_noop():
    assert _run("ps.set_probe_seed(5,'config'); ps.set_probe_seed(None); print(ps.probe_seed())") == "5"


def test_setting_seed_reseeds_numpy_and_torch():
    out = _run(
        """
        import numpy as np, torch
        ps.set_probe_seed(11, 'config'); a = (np.random.rand(3), torch.rand(3))
        ps.set_probe_seed(11, 'config'); b = (np.random.rand(3), torch.rand(3))
        ps.set_probe_seed(12, 'config'); c = (np.random.rand(3), torch.rand(3))
        print(bool(np.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])),
              bool(np.allclose(a[0], c[0])))
        """
    )
    same_seed_reproducible, different_seed_collides = out.split()
    assert same_seed_reproducible == "True"
    assert different_seed_collides == "False"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_samplers_derive_from_probe_seed(seed):
    """Data order -- not just weight init -- must vary with the seed.

    DistributedSampler was constructed with no seed= (torch default 0) and
    ShardOrderDistributedSampler with a hardcoded seed=0, so on the cached path
    (which has no augmentation either) head init was the ONLY thing that varied
    between "seeds".
    """
    out = _run(
        f"""
        import torch
        from torch.utils.data.distributed import DistributedSampler
        ps.set_probe_seed({seed}, 'config')
        s = DistributedSampler(list(range(64)), num_replicas=1, rank=0,
                               shuffle=True, seed=ps.probe_seed())
        s.set_epoch(0)
        print(','.join(map(str, list(s)[:8])))
        """
    )
    assert out, "sampler produced no indices"
    _ORDERS.setdefault(seed, out)


_ORDERS: dict = {}


def test_distinct_seeds_give_distinct_order():
    """Runs after the parametrized test above has populated _ORDERS."""
    if len(_ORDERS) < 2:
        pytest.skip("needs the parametrized sampler test to have run")
    assert len(set(_ORDERS.values())) == len(_ORDERS), (
        f"different seeds produced identical sample order: {_ORDERS}"
    )
