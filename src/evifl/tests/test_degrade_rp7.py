"""New degradations (motion artefact, label errors): reproducible, change only what they should, old scenarios unaffected."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402,F401
from degrade import SCENARIOS, add_motion, apply_label, apply_scenario, sub_rng  # noqa: E402


def _toy():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
    m = np.zeros((6, 32, 32), np.uint8)
    m[:4, 10:20, 10:20] = 1
    pid = np.array(["a", "a", "a", "b", "b", "b"])
    return x, m, pid


def test_motion_reproducible_and_changes_image():
    x, _, _ = _toy()
    a = add_motion(x[0], 0.3, sub_rng("t", "p"))
    b = add_motion(x[0], 0.3, sub_rng("t", "p"))
    assert np.array_equal(a, b) and a.shape == x[0].shape and a.dtype == np.uint8
    assert not np.array_equal(a, x[0])
    assert np.array_equal(add_motion(x[0], 0.0, sub_rng("t", "p")), x[0])     # returned unchanged when no k-space line is replaced


def test_label_only_changes_masks_of_bad_site():
    x, m, pid = _toy()
    site = next(iter(SCENARIOS["SLab"]))
    y, _ = apply_scenario("SLab", site, x, pid)
    assert np.array_equal(y, x)                                    # image unchanged
    ml = apply_label("SLab", site, m, pid)
    assert not np.array_equal(ml, m) and ml.dtype == m.dtype
    assert np.array_equal(ml, apply_label("SLab", site, m, pid))   # reproducible
    assert apply_label("SLab", "other hospital", m, pid) is m
    assert apply_label("S1", site, m, pid) is m                    # old scenarios do not change the labels
