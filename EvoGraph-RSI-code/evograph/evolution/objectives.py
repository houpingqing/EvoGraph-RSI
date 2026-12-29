"""Scores for reference-first probability vectors."""

import numpy as np


def hit(p):
    return (p[:, 0] > p[:, 1:].max(1)).astype(int)


def brier(p):
    return np.sum((p - np.array([1.0, 0.0, 0.0, 0.0])) ** 2, axis=1)


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]
