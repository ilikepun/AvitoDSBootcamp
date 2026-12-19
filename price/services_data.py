from dataclasses import dataclass

import numpy as np

from price.candidates import Dataset
from price.common import metrics


@dataclass
class Slice:
    data: Dataset
    values: np.ndarray
    fold: np.ndarray

    @property
    def p1(self):
        cb, bert, linear = self.values[:, :3].T
        return 0.6 * (0.4 * cb + 0.6 * bert) + 0.4 * linear

    @property
    def p3(self):
        return 0.55 * self.p1 + 0.45 * self.values[:, 3]

    @property
    def ceiling(self):
        return self.values.max(axis=1)

    def decode(self, prob, t):
        return self.data.decode(prob, {"Services": t})

    def evaluate(self, pred):
        return metrics(self.data.chats, pred)["Services"]
