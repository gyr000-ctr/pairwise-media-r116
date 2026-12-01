import math

import pytest

import normalquant

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _n():
    return normalquant.NormalQuant(8)

CASES = [
    ("encode", lambda: isinstance(_n().encode((0.0, 0.0, 1.0)), int)),
    ("decode", lambda: len(_n().decode(_n().encode((0.0, 0.0, 1.0)))) == 3),
    ("pole", lambda: abs(_n().decode(_n().encode((0.0, 0.0, 1.0)))[2] - 1.0) < 0.1),
    ("unit", lambda: abs(math.sqrt(sum(c * c for c in _n().decode(_n().encode((0.6, 0.0, 0.8))))) - 1.0) < 1e-9),
    ("step", lambda: abs(_n().step() - 2.0 / 255) < 1e-12),
    ("bad_bits", lambda: _raises(lambda: normalquant.NormalQuant(0))),
    ("bad_zero", lambda: _raises(lambda: _n().encode((0.0, 0.0, 0.0)))),
    ("bad_vec", lambda: _raises(lambda: _n().encode((0.0, 0.0)))),
    ("type", lambda: isinstance(_n().encode((0.0, 0.0, 1.0)), int)),
    ("det", lambda: _n().encode((0.0, 0.0, 1.0)) == _n().encode((0.0, 0.0, 1.0))),
    ("nan", lambda: _raises(lambda: _n().encode((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _n().decode(0) is not None),
    ("dec_type", lambda: isinstance(_n().decode(0), tuple)),
    ("step_type", lambda: isinstance(_n().step(), float)),
    ("float", lambda: isinstance(_n().decode(1)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
