from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
NEURAL = PROCESSED / "neural"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

# Steinmetz et al. 2019, Neuromatch Academy release (OSF project hygbm)
RAW_FILES = {
    "steinmetz_part0.npz": ("https://osf.io/agvxh/download",
                            "dd888b66b18cf23f01d22f2715d68adc99019276bba5d4a85605c9c4509b7779"),
    "steinmetz_part1.npz": ("https://osf.io/uv3mw/download",
                            "2bb8c0ef44beec8d50f6dab068c3b1fb54f4f7f814c54926c04f77d411a96a8f"),
    "steinmetz_part2.npz": ("https://osf.io/ehmw2/download",
                            "2da149af3bc70d223c03c3ca4b25d4425472a3031bc42e98bbccbdc8b0c4d1bd"),
}

BIN = 0.01
STIM_ONSET = 0.5
N_BINS = 250
TIME = (np.arange(N_BINS) + 0.5) * BIN - STIM_ONSET
STIM_BIN = int(round(STIM_ONSET / BIN))

CONTRASTS = (0.0, 0.25, 0.5, 1.0)

MIN_BASELINE_HZ = 0.5
MIN_UNITS = 20

RT_MIN = 0.10
RT_MAX = 1.50

DRIVE_SMOOTH_S = 0.02

SEED = 2026
