"""Closures in eval.main() must be defined before they are called.

A closure referenced above its own `def` raises UnboundLocalError at runtime,
not at import — so it survives every syntax check and unit test and only fires
on the specific path that calls it.

That is exactly what happened: `_load_optim_shards` was defined ~120 lines
BELOW its call in the resume block. The resume path is only taken on a chain
link's second run, so the bug lay dormant through a full gate and ~3h of
training, then fired at the first link boundary. Worse, the surrounding
`except Exception` caught the UnboundLocalError and treated it as a corrupt
checkpoint, silently restarting a 6-epoch run from epoch 0 (job 8791832).

This test is static (ast only) so it runs anywhere, no accelerator needed.
"""

import ast
import os

import pytest

_EVAL = os.path.join(
    os.path.dirname(__file__), "..", "evals", "video_classification_frozen", "eval.py"
)


def _main_fn():
    tree = ast.parse(open(os.path.abspath(_EVAL)).read())
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            return n
    pytest.fail("eval.py has no main()")


def test_no_closure_used_before_definition():
    main = _main_fn()
    defs = {
        n.name: n.lineno
        for n in ast.iter_child_nodes(main)
        if isinstance(n, ast.FunctionDef)
    }
    assert defs, "expected nested helper functions in main()"

    violations = []
    for call in ast.walk(main):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
            continue
        name = call.func.id
        if name in defs and call.lineno < defs[name]:
            violations.append(f"{name}() called at line {call.lineno} but defined at {defs[name]}")

    assert not violations, (
        "closure used before definition -- raises UnboundLocalError at runtime:\n  "
        + "\n  ".join(violations)
    )


def test_resume_failure_raises_instead_of_restarting():
    """A failed resume must not fall back to epoch 0 and overwrite the checkpoint."""
    src = open(os.path.abspath(_EVAL)).read()
    assert 'f"Resume from {resume_path} failed.' in src
    assert "starting from epoch 0" not in src
