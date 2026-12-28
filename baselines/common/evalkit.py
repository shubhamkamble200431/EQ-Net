import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from eqnet.metrics import score


def report(outdir, model, level, preds, refs, lang="en"):
    os.makedirs(outdir, exist_ok=True)
    metrics = {k: float(v) for k, v in score(preds, refs, lang).items()}
    with open(os.path.join(outdir, f"metrics_{level}.json"), "w") as f:
        json.dump({"model": model, "level": level, "metrics": metrics}, f, indent=1)
    with open(os.path.join(outdir, f"predictions_{level}.json"), "w") as f:
        json.dump({"predictions": preds, "references": refs}, f, indent=1, ensure_ascii=False)
    print(json.dumps(metrics), flush=True)
    return metrics
