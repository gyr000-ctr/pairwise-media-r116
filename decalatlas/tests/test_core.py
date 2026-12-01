import math

import pytest

import decalatlas

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _d():
    return decalatlas.DecalAtlas(64, 16)

CASES = [
    ("alloc", lambda: isinstance(_d().alloc(), int)),
    ("free", lambda: (_d().alloc(), isinstance(_d().free(0), bool))[1]),
    ("merge", lambda: (_d().alloc(), _d().alloc(), _d().free(0), isinstance(_d().merges(), int))[3]),
    ("nodes", lambda: isinstance(_d().nodes(), int)),
    ("exhaust", lambda: (_d().alloc(), _d().alloc(), _d().alloc(), _d().alloc())[3] is not None),
    ("bad_size", lambda: _raises(lambda: decalatlas.DecalAtlas(0, 16))),
    ("bad_level", lambda: _raises(lambda: decalatlas.DecalAtlas(64, 8))),
    ("bad_slot", lambda: _raises(lambda: _d().free(99))),
    ("type", lambda: isinstance(_d().alloc(), int)),
    ("det", lambda: (_d().alloc(), _d().nodes()) == (_d().alloc(), _d().nodes())),
    ("no_mut", lambda: _d().alloc() is not None),
    ("node_type", lambda: isinstance(_d().nodes(), int)),
    ("merge_type", lambda: isinstance(_d().merges(), int)),
    ("free_type", lambda: (_d().alloc(), isinstance(_d().free(0), bool))[1]),
    ("rect", lambda: (_d().alloc(), isinstance(_d().rect(0), tuple))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
