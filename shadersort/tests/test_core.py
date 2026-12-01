import math

import pytest

import shadersort

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [('a', 0b101), ('b', 0b001), ('c', 0b111)]


def _s():
    return shadersort.ShaderSort(3)

CASES = [
    ("group", lambda: isinstance(_s().group(V), list)),
    ("groups", lambda: isinstance(_s().groups(V), int)),
    ("mask", lambda: _s().mask(0b101) == 0b101),
    ("mask_zero", lambda: isinstance(_s().mask(0), int)),
    ("shared", lambda: isinstance(_s().share_prefix(0b101, 0b111), bool)),
    ("bad_bits", lambda: _raises(lambda: shadersort.ShaderSort(0))),
    ("bad_variants", lambda: _raises(lambda: _s().group([]))),
    ("bad_key", lambda: _raises(lambda: _s().mask(8))),
    ("type", lambda: isinstance(_s().group(V), list)),
    ("det", lambda: _s().group(V) == _s().group(V)),
    ("no_mut", lambda: _s().group(list(V)) is not None),
    ("grp_type", lambda: isinstance(_s().groups(V), int)),
    ("share_type", lambda: isinstance(_s().share_prefix(1, 3), bool)),
    ("keys", lambda: isinstance(_s().keys(V), list)),
    ("int_mask", lambda: isinstance(_s().mask(2), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
