"""Loader knobs that must resolve identically everywhere they are read or logged.

Dependency-free on purpose (no webdataset/decord import), so the trainer's THROUGHPUT
KNOBS line can log the RESOLVED value from the same function the loader uses.
"""

import os

# Per-source WDS sample-shuffle buffer depth. The CODE default stays 1000: changing it
# re-orders every recipe that does not set the env (a recipe change). The buffer holds
# UNDECODED samples, one per source per worker; at 256n x 16 sources 1000 filled ~700 GB
# host RAM/node. The depth-10 pin for the verified production recipes lives in
# scripts/vitG384_256n_daos.sh. scripts/aurora_runtime_manifest.py SHUFFLE_CODE_DEFAULT
# mirrors this value (tests/test_aurora_loader_options.py pins them together).
SHUFFLE_ENV = "VJEPA_SHUFFLE_BUFFER"
CODE_DEFAULT_SHUFFLE_BUFFER = 1000


def resolve_shuffle_buffer(explicit=None, environ=None):
    """Return ``(depth, source)``, source in {"arg", "env", "code_default"}.

    Precedence: explicit argument > VJEPA_SHUFFLE_BUFFER (read at call time) > code
    default. A malformed env value raises instead of silently falling back to 1000.
    """
    if explicit is not None:
        return int(explicit), "arg"
    environ = os.environ if environ is None else environ
    raw = environ.get(SHUFFLE_ENV)
    if raw is None:
        return CODE_DEFAULT_SHUFFLE_BUFFER, "code_default"
    try:
        val = int(str(raw).strip())
    except ValueError:
        val = -1
    if val < 0:
        raise ValueError(f"{SHUFFLE_ENV}={raw!r}: expected an integer >= 0")
    return val, "env"
