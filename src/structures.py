from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidateIndex:
    dialog_indices: np.ndarray
    spans: np.ndarray


@dataclass(frozen=True)
class BaseFeatures:
    numeric_features: np.ndarray
    text_features: list[tuple[str, ...]]
    labels: np.ndarray
    candidates: CandidateIndex


@dataclass(frozen=True)
class ClassicFeatures(BaseFeatures):
    dialog_texts: list[str]
