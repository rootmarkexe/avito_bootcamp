import json
from pathlib import Path

import numpy as np


def dump(path, obj):
    Path(path).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf8",
    )
