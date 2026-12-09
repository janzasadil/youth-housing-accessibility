import numpy as np


def gross_to_net_2025(gross):
    """Continuous standard-employee approximation, only within audited domain."""
    x = np.asarray(gross, dtype=float)
    if not np.isfinite(x).all() or np.any((x < 20800) | (x > 139600)):
        raise ValueError("Outside supported 2025 gross range [20,800, 139,600]")
    out = x - .071*x - .045*x - np.maximum(0, .15*x - 2570)
    return float(out) if out.ndim == 0 else out


def rounded_comparison_2025(gross):
    """Monthly withholding comparison: rounded tax base and employee deductions."""
    gross_to_net_2025(gross)
    x = np.asarray(gross, dtype=float)
    tax = np.maximum(0, np.ceil(np.ceil(x / 100) * 100 * .15) - 2570)
    health_total = np.ceil(.135 * x)
    health_employee = np.ceil(health_total / 3)
    return x - np.ceil(.071*x) - health_employee - tax
