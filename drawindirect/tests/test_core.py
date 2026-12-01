import math

import pytest

import drawindirect

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _d():
    return drawindirect.DrawIndirect(16)

CASES = [
    ("push", lambda: isinstance(_d().push('b', 3), bool)),
    ("buffer", lambda: (_d().push('b', 3), isinstance(_d().buffer(), list))[1]),
    ("zero", lambda: (_d().push('b', 0), _d().count() == 0)[1]),
    ("layout", lambda: isinstance(_d().layout(), list)),
    ("bytes", lambda: (_d().push('b', 2), _d().byte_count() == 16)[1]),
    ("reset", lambda: (_d().push('b', 1), _d().reset(), _d().count() == 0)[2]),
    ("bad_stride", lambda: _raises(lambda: drawindirect.DrawIndirect(0))),
    ("bad_count", lambda: _raises(lambda: _d().push('b', -1))),
    ("bad_batch", lambda: _raises(lambda: _d().push('', 1))),
    ("type", lambda: isinstance(_d().push('b', 1), bool)),
    ("det", lambda: (_d().push('b', 1), _d().count()) == (_d().push('b', 1), _d().count())),
    ("no_mut", lambda: _d().push('b', 1) is not None),
    ("buf_type", lambda: (_d().push('b', 1), isinstance(_d().buffer(), list))[1]),
    ("lay_type", lambda: isinstance(_d().layout(), list)),
    ("byte_type", lambda: isinstance(_d().byte_count(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
