import numpy as np

from data_utils import candidate_records, fingerprint
from structures import CandidateIndex


def index_from_rows(rows):
    return CandidateIndex(
        dialog_indices=np.asarray([index for index, _ in rows], dtype=int),
        spans=np.asarray([record["span"] for _, record in rows], dtype=object),
    )


def view(dialogs):
    rows = list(candidate_records(dialogs))
    return index_from_rows(rows), fingerprint(dialogs, rows)


def load_scores(folder, prefix, name, expected, length):
    path = folder / f"{prefix}_{name}.npz"
    if prefix == "neural" and not path.exists():
        path = folder / f"rubert_{name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["fingerprint"].item()) != expected:
            raise ValueError(f"Candidate order/data mismatch: {prefix}_{name}")
        scores = archive["scores"]
    if (
        scores.shape != (length,)
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError(f"Invalid scores {prefix}_{name}")
    return scores
