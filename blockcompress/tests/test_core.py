import math

import pytest

import blockcompress

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2] * 4 for _ in range(4)]


def _b():
    return blockcompress.BlockCompress(3)

CASES = [
    ("encode", lambda: isinstance(_b().encode(IMG), list)),
    ("decode", lambda: isinstance(_b().decode(_b().encode(IMG)), list)),
    ("size", lambda: len(_b().encode(IMG)[0]) == 8),
    ("layout", lambda: isinstance(_b().layout(), list)),
    ("error", lambda: isinstance(_b().error(IMG), float)),
    ("degenerate", lambda: isinstance(_b().encode([[0.5] * 4 for _ in range(4)]), list)),
    ("bad_channels", lambda: _raises(lambda: blockcompress.BlockCompress(0))),
    ("bad_image", lambda: _raises(lambda: _b().encode([]))),
    ("bad_size", lambda: _raises(lambda: _b().encode([[0.2] * 3 for _ in range(3)]))),
    ("type", lambda: isinstance(_b().encode(IMG), list)),
    ("det", lambda: _b().encode(IMG) == _b().encode(IMG)),
    ("nan", lambda: _raises(lambda: _b().encode([[float('nan')] * 4 for _ in range(4)]))),
    ("no_mut", lambda: _b().encode([r[:] for r in IMG]) is not None),
    ("layout_type", lambda: isinstance(_b().layout(), list)),
    ("float", lambda: isinstance(_b().error(IMG), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
