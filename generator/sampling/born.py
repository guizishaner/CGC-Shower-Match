"""Kinematic support and rapidity settings for the Born proposal."""

import math

import numpy as np

from ..runtime import root_s, settings


def shape():
    return settings()["sampling"]["born"]


def maximum():
    return root_s() * math.sqrt(settings()["target"]["gbw"]["x_start"])


def limits(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (root_s() * settings()["target"]["gbw"]["x_start"])), np.log(root_s() / p)
