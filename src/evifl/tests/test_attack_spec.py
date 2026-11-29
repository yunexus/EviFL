"""Attack descriptions (src/data/attack_spec.py): behaviour of the existing formats unchanged; correct rounds for collusion and intermittent attacks."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from attack_spec import active  # noqa: E402


def test_old_format_unchanged():
    assert not active("HT:10:noise", "HT", 9) and active("HT:10:noise", "HT", 10) and active("HT:10:noise", "HT", 50)
    assert not active("HT:10:noise", "FG", 30) and not active("", "HT", 30)


def test_collusion_and_schedules():
    assert active("HT+FG:10:maskflip", "FG", 12) and active("HT+FG:10:maskflip", "HT", 12) and not active("HT+FG:10:maskflip", "CS", 12)
    assert [r for r in range(1, 51) if active("HT:only25:noise", "HT", r)] == [25]
    assert [r for r in range(1, 51) if active("HT:every5from10:noise", "HT", r)] == [10, 15, 20, 25, 30, 35, 40, 45, 50]


def test_dodge_avoids_public_spot_rounds():
    """Predictive attacker: cheats only in rounds in which the old public rule does not draw it."""
    import attack_spec as A
    for seed in range(5):
        for t in range(10, 51):
            act = A.active("HT:dodge10:noise", "HT", t, seed=seed)
            assert act == (not A.spot_public(seed, t, "HT"))
        assert not A.active("HT:dodge10:noise", "HT", 9, seed=seed)
        assert not A.active("HT:dodge10:noise", "CS", 20, seed=seed)


def test_poison_update():
    """E3 malicious update: theta' = theta_g + scale (theta - theta_g), only floating-point parameters changed."""
    import sys, os, importlib.util, torch
    spec = importlib.util.spec_from_file_location("fl_e00_poison_only", os.path.join(os.path.dirname(__file__), "..", "..", "fl", "fl_e00.py"))
    src = open(spec.origin, encoding="utf-8").read()
    ns = {}
    exec(src[src.index("def _scaled_update"):src.index("POISON_KINDS =")], ns)
    g = {"w": torch.zeros(3), "n": torch.tensor(5)}
    s = {"w": torch.ones(3), "n": torch.tensor(6)}
    f = ns["_scaled_update"](-1.0)(g, s)
    assert torch.equal(f["w"], -torch.ones(3)) and int(f["n"]) == 6
