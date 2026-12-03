# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections import Counter
from typing import Any

import Levenshtein
import torch
from torchmetrics import Metric

from emg2qwerty.data import LabelData


def model_error_counts(prediction: str, target: str) -> dict[str, int]:
    """Edit errors of ``prediction`` against ``target``, named from the model's
    point of view: ``I`` = keys the model emitted that are not in the target,
    ``D`` = target keys the model missed, ``S`` = substitutions, ``N`` = target
    length. (`Levenshtein.editops(prediction, target)` edits the prediction into
    the target, so its "insert" is a model deletion and its "delete" a model
    insertion.)"""
    ops = Counter(op for op, _, _ in Levenshtein.editops(prediction, target))
    return {"I": ops["delete"], "D": ops["insert"], "S": ops["replace"], "N": len(target)}


class CharacterErrorRates(Metric):
    """Character-level error rates metrics based on Levenshtein edit-distance
    between the predicted and target sequences.

    Returns a dictionary with the following metrics:
    - ``CER``: Character Error Rate
    - ``IER``: Insertion Error Rate
    - ``DER``: Deletion Error Rate
    - ``SER``: Substitution Error Rate

    As an instance of ``torchmetric.Metric``, synchronization across all GPUs
    involved in a distributed setting is automatically performed on every call
    to ``compute()``."""

    def __init__(self, **kwargs: dict[str, Any]) -> None:
        super().__init__(**kwargs)

        self.add_state("insertions", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("deletions", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("substitutions", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("target_len", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, prediction: LabelData, target: LabelData) -> None:
        # Use Levenshtein.editops rather than Levenshtein.distance to
        # break down errors into insertions, deletions and substitutions.
        # NOTE (kept as released, so logged metrics stay comparable across runs):
        # the edits turn the prediction into the target, so "insert" is a key the
        # model MISSED. ``IER`` is therefore the model's deletion rate and ``DER``
        # its insertion rate; ``CER`` is unaffected. Use `model_error_counts`
        # (and scripts/collect_results.py, which swaps them back) for analysis.
        editops = Levenshtein.editops(prediction.text, target.text)
        edits = Counter(op for op, _, _ in editops)

        # Update running counts
        self.insertions += edits["insert"]
        self.deletions += edits["delete"]
        self.substitutions += edits["replace"]
        self.target_len += len(target)

    def compute(self) -> dict[str, float]:
        def _error_rate(errors: torch.Tensor) -> float:
            return float(errors.item() / self.target_len.item() * 100.0)

        return {
            "CER": _error_rate(self.insertions + self.deletions + self.substitutions),
            "IER": _error_rate(self.insertions),
            "DER": _error_rate(self.deletions),
            "SER": _error_rate(self.substitutions),
        }
