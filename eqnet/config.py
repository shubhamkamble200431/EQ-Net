import json
import os


def load_config(path, **overrides):
    with open(path) as f:
        cfg = json.load(f)
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def save_config(cfg, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)


def load_run_config(run_dir, **overrides):
    return load_config(os.path.join(run_dir, "config.json"), **overrides)
