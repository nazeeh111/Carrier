"""Declared simulated hardware scenarios, not a price list or measured GPU data."""

from carrier.schedule import Link

# Link name, nominal full-duplex Gbit/s in each direction, one-way us,
# first and second device rates ($/h), egress ($/decimal GB) on both directions.
CALIBRATION = [
    Link("probe-edge", 0.35, 900),
    Link("probe-rack", 15, 12),
    Link("probe-fabric", 160, 2.4),
    Link("probe-campus", 3.5, 65),
    Link("probe-regional", 24, 440),
]
HELD_OUT = [
    Link("fabric400", 400, 0.9),
    Link("fabric100", 100, 4, 1, 0.32),
    Link("rack50", 50, 8),
    Link("rack25", 25, 16, 1, 0.32),
    Link("campus10", 10, 25),
    Link("campus5", 5, 40, 1, 0.18),
    Link("metro40", 40, 225, 1, 0.2),
    Link("metro10", 10, 125, 1, 0.22, 0.015),
    Link("regional25", 25, 450, 1, 0.35),
    Link("wan100", 100, 2400, 1, 0.1),
    Link("studio2", 2, 28, 1, 0.12),
    Link("office1", 1, 18, 1, 0.18),
    Link("metered1", 1, 70, 1, 0.06, 0.05),
    Link("fiber750", 0.75, 12, 1, 0.1),
    Link("fiber500", 0.5, 25, 1, 0.15),
    Link("broadband200", 0.2, 180, 1, 0.06),
    Link("distant2", 2, 6500, 1, 0.07, 0.02),
    Link("satellite50", 0.05, 24000, 1, 0.03, 0.08),
]
SEEDS = [107, 211, 307]
CAP = 200
PRIMARY = 2.85
SECONDARY = 2.65
CHECK_EVERY = 10
FULL = ("serial", "single", "adamw")
BASELINES = ("dense", "owner", "exponents", "deflate", "vote", "ef", "stream")
