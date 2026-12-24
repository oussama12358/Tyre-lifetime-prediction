"""Explicit SI unit conversions used across the project."""
from __future__ import annotations

import numpy as np

KM_TO_M = 1000.0
M_TO_MM = 1000.0
KPA_TO_PA = 1000.0
KGF_TO_N = 9.80665
BAR_TO_KPA = 100.0


def km_to_m(x):
    return np.asarray(x, dtype=float) * KM_TO_M


def m_to_mm(x):
    return np.asarray(x, dtype=float) * M_TO_MM


def kpa_to_pa(x):
    return np.asarray(x, dtype=float) * KPA_TO_PA


def kmh_to_ms(x):
    return np.asarray(x, dtype=float) / 3.6


def celsius_to_kelvin(x):
    return np.asarray(x, dtype=float) + 273.15


def kgf_to_newton(x):
    return np.asarray(x, dtype=float) * KGF_TO_N


def bar_to_kpa(x):
    return np.asarray(x, dtype=float) * BAR_TO_KPA
