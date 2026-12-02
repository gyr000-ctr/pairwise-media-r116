"""drawindirect 题面硬约束的额外回归测试（仅标准库 + pytest）。

可见的 test_core.py 是 15 条冒烟用例；本文件把题面中可测的约束固化为
回归：计数压缩与实例参数逐项一致（<=1e-12）、零实例批次剔除、布局可
导出且字节数与解析式一致（<=1e-12）、追加与重置、万批性能上界、
非法批次数与非法实例数可区分报错、确定性。
"""

import math
import random
import struct
import time

import pytest

import drawindirect
from drawindirect import (
    DrawIndirect,
    DrawIndirectError,
    InvalidStrideError,
    InvalidBatchError,
    InvalidInstanceCountError,
)


# --------------------------------------------------------------------- #
# 异常体系可区分
# --------------------------------------------------------------------- #
def test_error_hierarchy_is_distinguishable():
    # 非法批次数（步长）与非法批次标识、非法实例数是三种不同类型，
    # 且都属于 ValueError 体系，兼容冒烟用例的 _raises(..., ValueError)。
    with pytest.raises(InvalidStrideError):
        DrawIndirect(0)
    with pytest.raises(ValueError):
        DrawIndirect(0)

    d = DrawIndirect(16)
    with pytest.raises(InvalidBatchError):
        d.push("", 1)
    with pytest.raises(InvalidInstanceCountError):
        d.push("b", -1)
    with pytest.raises(InvalidInstanceCountError):
        d.push("b", 2 ** 32)
    with pytest.raises(ValueError):
        d.push("b", -1)

    assert not issubclass(InvalidBatchError, InvalidInstanceCountError)
    assert not issubclass(InvalidInstanceCountError, InvalidBatchError)
    assert not issubclass(InvalidStrideError, InvalidBatchError)
    for exc in (InvalidStrideError, InvalidBatchError, InvalidInstanceCountError):
        assert issubclass(exc, ValueError)
        assert issubclass(exc, DrawIndirectError)

    # 校验顺序：批次标识先于实例数，空批次名报批次类错误。
    with pytest.raises(InvalidBatchError):
        d.push("", -1)
    # bool 既不是合法步长也不是合法计数。
    with pytest.raises(InvalidStrideError):
        DrawIndirect(True)
    with pytest.raises(InvalidInstanceCountError):
        d.push("b", True)


def test_stride_must_be_multiple_of_four_and_hold_command():
    for bad in (0, -16, 4, 8, 12, 17, 20.0):
        with pytest.raises(InvalidStrideError):
            DrawIndirect(bad)
    for good in (16, 32, 48):
        DrawIndirect(good)
    with pytest.raises(InvalidStrideError):
        DrawIndirect(16, instance_words=0)


# --------------------------------------------------------------------- #
# 零实例批次剔除（计数为 0 的批次不计入，可测）
# --------------------------------------------------------------------- #
def test_zero_instance_batches_are_culled():
    d = DrawIndirect(16)
    assert d.push("zero", 0) is False
    assert d.count() == 0
    assert d.batches() == []
    assert d.commands() == []
    assert d.buffer() == []
    assert d.buffer_bytes() == b""
    # 空缓冲的 byte_count 退回单条命令的布局单元（stride）。
    assert d.byte_count() == 16
    assert isinstance(d.byte_count(), int)

    d.push("a", 2)
    d.push("zero", 0)          # 穿插的零批次不影响计数与顺序
    d.push("b", 1)
    assert d.count() == 2
    assert d.batches() == ["a", "b"]


def test_zero_push_removes_existing_batch_and_revival_appends_at_end():
    d = DrawIndirect(16)
    d.push("a", 1)
    d.push("b", 2)
    d.push("c", 3)
    assert d.push("b", 0) is False
    assert d.count() == 2
    assert d.batches() == ["a", "c"]
    assert d.instance_count() == 4

    # 被剔除后再次以正计数追加：作为新记录排到末尾，计数重新累计。
    assert d.push("b", 4) is True
    assert d.batches() == ["a", "c", "b"]
    assert d.commands()[2][1] == 4


# --------------------------------------------------------------------- #
# 计数压缩：同名批次合并、计数累加、顺序确定
# --------------------------------------------------------------------- #
def test_merge_same_batch_accumulates_counts_and_preserves_order():
    d = DrawIndirect(16)
    assert d.push("a", 2) is True
    d.push("b", 1)
    d.push("a", 3)           # 同名合并：计数 2+3=5，位置保持在 b 前
    assert d.count() == 2
    assert d.batches() == ["a", "b"]
    counts = {name: cmd[1] for name, cmd in zip(d.batches(), d.commands())}
    assert counts == {"a": 5, "b": 1}
    assert d.instance_count() == 6

    # first_instance 是此前存活批次实例数的前缀和。
    cmds = d.commands()
    assert cmds[0][3] == 0
    assert cmds[1][3] == 5
    assert [c[1] for c in cmds] == [5, 1]


def test_first_instance_prefix_sum_matches_payload_offsets():
    rng = random.Random(7)
    d = DrawIndirect(24, instance_words=2)
    sizes = [rng.randint(1, 9) for _ in range(12)]
    for i, n in enumerate(sizes):
        d.push("batch-%02d" % i, n)

    cmds = d.commands()
    prefix = 0
    for cmd, n in zip(cmds, sizes):
        assert cmd[1] == n
        assert cmd[3] == prefix
        # 命令里的 first_instance 与实例区字节偏移解析式一致。
        assert cmd[3] * d.instance_stride == prefix * d.instance_stride
        prefix += n
    assert d.instance_count() == sum(sizes)


# --------------------------------------------------------------------- #
# 参数打包：压缩后实例集合与输入逐项一致（<=1e-12）
# --------------------------------------------------------------------- #
def test_packed_instances_roundtrip_itemwise_within_tolerance():
    d = DrawIndirect(16, instance_words=3)
    values_a = [0.0, 1.0, -1.0, math.pi, -1.5e200, 7e-300, 3.141592653589793, 42.0, -0.0]
    values_b = [2.5, -2.5, 1e100]
    d.push("a", 3, values_a)
    d.push("b", 1, values_b)
    d.push("a", 0)  # 剔除后...
    d.push("a", 3, values_a)  # ...以原参数重建

    got_a = d.instances("a")
    assert len(got_a) == 3
    flat_a = [x for tup in got_a for x in tup]
    for got, want in zip(flat_a, values_a):
        # f64 往返逐位一致，误差为 0；题面容差 1e-12。
        assert abs(got - want) <= 1e-12
    assert got_a[2] == (3.141592653589793, 42.0, -0.0)
    assert math.copysign(1.0, got_a[2][2]) == -1.0  # 负零的位模式保留
    assert d.instances("b") == [(2.5, -2.5, 1e100)]

    # 全局视图按命令顺序、批次内按追加顺序，与输入逐项一致。
    # 注意 "a" 曾被零计数剔除后重建，按复活追加语义排在 "b" 之后。
    all_inst = d.all_instances()
    expected = [("b", tuple(values_b))]
    expected += [("a", tuple(values_a[i:i + 3])) for i in range(0, 9, 3)]
    assert [name for name, _ in all_inst] == ["b", "a", "a", "a"]
    assert all_inst == expected
    for (bn, tup), (en, etup) in zip(all_inst, expected):
        assert bn == en
        for x, y in zip(tup, etup):
            assert abs(x - y) <= 1e-12


def test_params_accept_nested_per_instance_sequences_and_ints():
    d = DrawIndirect(16, instance_words=2)
    d.push("a", 2, [[1, 2], (3, 4)])
    d.push("b", 1, [5, 6])  # 扁平序列
    assert d.instances("a") == [(1.0, 2.0), (3.0, 4.0)]
    assert d.instances("b") == [(5.0, 6.0)]

    with pytest.raises(DrawIndirectError):
        DrawIndirect(16).push("x", 2, [1.0])          # 数量不匹配
    with pytest.raises(DrawIndirectError):
        DrawIndirect(16).push("x", 1, ["nope"])      # 非数值
    with pytest.raises(DrawIndirectError):
        DrawIndirect(16).push("x", 1, [[1.0, 2.0]])  # 每条实例长度不符


def test_command_words_and_payload_decode_from_raw_bytes():
    d = DrawIndirect(32, instance_words=1)
    d.push("a", 2, [1.5, 2.5], index_count=10, first_index=3)
    d.push("b", 1, [3.5], index_count=7)
    data = d.buffer_bytes()

    # 命令区：每条 32 字节，前 16 字节为 4 个 u32，后 16 字节补零。
    cmd0 = struct.unpack_from("<4I", data, 0)
    cmd1 = struct.unpack_from("<4I", data, 32)
    assert cmd0 == (10, 2, 3, 0)
    assert cmd1 == (7, 1, 0, 2)
    assert data[16:32] == b"\x00" * 16
    assert data[48:64] == b"\x00" * 16

    # 实例区紧随命令区，f64 小端可直接解码。
    payload = data[2 * 32:]
    assert struct.unpack("<3d", payload) == (1.5, 2.5, 3.5)
    # buffer() 是同一字节流的 u32 字视图。
    assert bytes(struct.pack("<%dI" % len(d.buffer()), *d.buffer())) == data


# --------------------------------------------------------------------- #
# 布局可导出，字节数与解析式一致（<=1e-12）
# --------------------------------------------------------------------- #
def test_layout_export_and_analytic_byte_counts():
    for stride, words in ((16, 1), (32, 2), (48, 3)):
        d = DrawIndirect(stride, instance_words=words)
        layout = d.layout()
        assert isinstance(layout, list)

        cmd_fields = [e for e in layout if e["region"] == "command"]
        inst_fields = [e for e in layout if e["region"] == "instance"]
        # 字段偏移连续、无重叠。
        for entries in (cmd_fields, inst_fields):
            for i, e in enumerate(entries):
                assert e["offset"] == sum(x["size"] for x in entries[:i])

        # 解析式 1：命令字段大小之和 == stride。
        cmd_sum = sum(e["size"] for e in cmd_fields)
        assert abs(cmd_sum - stride) <= 1e-12
        # 解析式 2：实例字段大小之和 == instance_words * 8。
        inst_sum = sum(e["size"] for e in inst_fields)
        assert abs(inst_sum - words * 8) <= 1e-12

        n, total = 5, 0
        rng = random.Random(11)
        sizes = [rng.randint(1, 6) for _ in range(n)]
        for i, k in enumerate(sizes):
            params = [float(v) for v in range(k * words)]
            d.push("b%d" % i, k, params)
            total += k

        analytic = n * stride + total * words * 8
        assert abs(d.byte_count() - analytic) <= 1e-12
        assert d.command_byte_count() == n * stride
        assert d.payload_byte_count() == total * words * 8
        # 物理字节流与解析字节数严格相等。
        assert len(d.buffer_bytes()) == analytic
        assert len(d.buffer()) * 4 == analytic
        # reset 后回到布局单元。
        d.reset()
        assert d.byte_count() == stride
        assert abs(d.byte_count() - stride) <= 1e-12


# --------------------------------------------------------------------- #
# 追加与重置
# --------------------------------------------------------------------- #
def test_append_and_reset():
    d = DrawIndirect(16)
    d.push("a", 1)
    d.push("b", 2)
    d.reset()
    assert d.count() == 0
    assert d.instance_count() == 0
    assert d.batches() == []
    assert d.buffer() == []
    assert d.buffer_bytes() == b""
    # 重置后缓冲可继续追加，且不受历史数据污染。
    d.push("c", 1, [9.0])
    assert d.batches() == ["c"]
    assert d.instances("c") == [(9.0,)]
    assert d.commands() == [(0, 1, 0, 0)]


# --------------------------------------------------------------------- #
# 确定性
# --------------------------------------------------------------------- #
def test_deterministic_output_across_runs():
    def run():
        d = DrawIndirect(24, instance_words=2)
        rng = random.Random(99)
        for i in range(20):
            name = "b%02d" % rng.randint(0, 7)
            n = rng.randint(0, 4)
            params = [rng.random() for _ in range(n * 2)]
            d.push(name, n, params)
        return d.buffer_bytes(), d.commands(), d.all_instances(), d.batches()

    assert run() == run() == run()


# --------------------------------------------------------------------- #
# 性能：1 万批次 <= 500 ms
# --------------------------------------------------------------------- #
def test_ten_thousand_batches_under_500ms():
    d = DrawIndirect(16)
    for _ in range(100):  # 预热
        d.push("warm", 1)
    d.reset()

    t0 = time.perf_counter()
    for i in range(10000):
        d.push("batch-%05d" % i, 1)
    # 物化（命令前缀和 + 参数缓冲）计入端到端耗时。
    data = d.buffer_bytes()
    words = d.buffer()
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"1 万批次耗时 {elapsed:.3f}s 超过 500ms"
    assert d.count() == 10000
    assert d.instance_count() == 10000
    assert len(data) == 10000 * 16 + 10000 * 8
    assert len(words) * 4 == len(data)
    # 前缀和在万批规模下仍解析正确：最后一条 first_instance == 9999。
    assert d.commands()[-1] == (0, 1, 0, 9999)
    assert d.commands()[0][3] == 0


def test_module_exports():
    assert drawindirect.DrawIndirect is DrawIndirect
    assert issubclass(drawindirect.DrawIndirectError, ValueError)
    assert drawindirect.InvalidBatchError is InvalidBatchError
    assert drawindirect.InvalidInstanceCountError is InvalidInstanceCountError
