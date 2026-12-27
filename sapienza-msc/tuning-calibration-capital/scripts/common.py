import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, ARR = ROOT / "results", ROOT / "results" / "arrays"
ARR.mkdir(parents=True, exist_ok=True)


def dump(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=1, default=conv))


def load(name):
    return json.loads((RES / f"{name}.json").read_text())
