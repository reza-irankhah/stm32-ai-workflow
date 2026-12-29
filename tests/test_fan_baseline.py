import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fan_baseline as fb  # noqa: E402
import train_fan_model as tm  # noqa: E402


def recording(label, slow, fast):
    """8 s with one sine in each band, amplitudes in mg."""
    t = np.arange(12800) / fb.FS
    g = np.random.default_rng(0).normal(0, 0.5, (12800, 3))
    g[:, 0] += slow * np.sin(2 * np.pi * 60 * t) + fast * np.sin(2 * np.pi * 450 * t) + 1000
    return {"label": label, "pwm_percent": "100"}, g


TRAIN = [recording("fan_normal", 10, 5), recording("fan_unbalanced", 80, 5), recording("fan_outlet_blocked", 12, 25)]


def test_limits_lie_between_the_groups():
    assert fb.best_limit(np.array([1.0, 2.0]), np.array([8.0, 9.0])) == pytest.approx(4)
    assert fb.best_limit(np.array([1.0, 2.0, 50.0]), np.array([8.0, 9.0, 10.0])) == pytest.approx(4)


def test_fit_and_predict():
    limits = fb.fit(TRAIN)
    r = tm.evaluate(lambda x: fb.predict(x, limits), [recording("fan_normal", 14, 7), recording("fan_unbalanced", 60, 20),
                                                     recording("fan_outlet_blocked", 9, 20)])
    assert r["window_accuracy"] == 1 and r["recordings_correct"] == "3 of 3"
