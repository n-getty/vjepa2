"""A bare `intact_mode: off` is a YAML boolean; the AC trainer must read it as "off"."""

import inspect

import yaml

import app.vjepa_droid.train as train_mod


def test_bare_off_is_accepted():
    assert yaml.safe_load("intact_mode: off") == {"intact_mode": False}
    assert 'str(cfgs_model.get("intact_mode") or "off").lower()' in inspect.getsource(train_mod)
