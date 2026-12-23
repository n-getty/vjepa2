"""A domain repo keeps its own apps and evals and runs them on this framework."""

import sys

import pytest

import app.main_dist_aurora as launcher
from app.scaffold import main as app_main
from evals.scaffold import main as eval_main


def _package(root, name, module):
    pkg = root / name / "thing"
    pkg.mkdir(parents=True)
    (root / name / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / f"{module}.py").write_text("def main(**kwargs):\n    return 'ran'\n")


def test_dotted_names_load_from_outside_the_framework(tmp_path, monkeypatch):
    _package(tmp_path, "dom_apps", "train")
    _package(tmp_path, "dom_evals", "eval")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert app_main("dom_apps.thing", args={}) == "ran"
    assert eval_main("dom_evals.thing", args_eval={}) == "ran"


def test_snapshot_from_domain_repo_holds_both(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _package(repo, "dom_evals", "eval")
    monkeypatch.chdir(repo)
    launcher.copy_code_folder(str(tmp_path / "code"))
    for path in ("dom_evals/thing/eval.py", "app/main_dist_aurora.py", "src/utils/distributed.py", "evals/scaffold.py"):
        assert (tmp_path / "code" / path).is_file(), path


def test_domain_repo_may_not_hide_framework_packages(tmp_path, monkeypatch):
    (tmp_path / "repo" / "evals").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "repo")
    with pytest.raises(RuntimeError, match="hide the framework"):
        launcher.copy_code_folder(str(tmp_path / "code"))
