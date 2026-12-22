"""Node-local dataset staging: one function for the copy list and the path remap."""

import os

_FILE_SUFFIXES = (".csv", ".txt", ".json", ".jsonl", ".parquet", ".tsv")


class StagingError(RuntimeError):
    pass


def dataset_remap(cfg, local_root):
    """[{section, src, dst}] for data.datasets + img_data.datasets.

    Only directories can be staged by basename; a file list of absolute paths
    cannot (its contents still point at the originals), so it is rejected.
    Pure string work: no filesystem scan.
    """
    plan, seen = [], {}
    for sec in ("data", "img_data"):
        section = cfg.get(sec)
        if not isinstance(section, dict):
            continue
        for p in section.get("datasets") or []:
            src = str(p).rstrip("/")
            name = os.path.basename(src)
            if name.lower().endswith(_FILE_SUFFIXES):
                raise StagingError(f"{sec}.datasets entry {p!r} is a file list; staging it is unsupported")
            if name in seen and seen[name] != src:
                raise StagingError(f"datasets {seen[name]!r} and {src!r} share basename {name!r}")
            seen[name] = src
            plan.append({"section": sec, "src": src, "dst": os.path.join(local_root, name)})
    return plan


def apply_dataset_remap(cfg, local_root):
    plan = dataset_remap(cfg, local_root)
    for sec in ("data", "img_data"):
        if isinstance(cfg.get(sec), dict) and "datasets" in cfg[sec]:
            cfg[sec]["datasets"] = [p["dst"] for p in plan if p["section"] == sec]
    return plan
