"""decalatlas 题面硬约束的回归测试（仅标准库 + pytest）。

可见的 ``tests/test_core.py`` 是 15 条冒烟用例；本文件把题面中可测的
量化约束固化为回归：

* 四叉树分配结果与暴力“行主序首次适配”逐项一致，矩形不重叠、
  不越界；
* 释放后兄弟全空必须向上合并，合并次数可测且与结构变化一致；
* 图集满时再分配返回 ``-1`` 而不是抛错；
* 节点数满足解析式（并与“占用集合决定的极小四叉树划分”独立模型
  逐项一致）；
* 一万次分配/释放不超过 600 ms；
* 非法图集尺寸、非法 level、非法槽位三类错误是可区分的不同类型。
"""

import random
import time

import pytest

import decalatlas
from decalatlas import (
    AtlasLevelError,
    AtlasSizeError,
    DecalAtlas,
    InvalidSlotError,
)


# --------------------------------------------------------------------- #
# 独立参考模型：不做树操作，只根据“当前占用槽位集合”推算结构。
# --------------------------------------------------------------------- #

def _brute_rect(size, level, idx):
    n = size // level
    gx, gy = idx % n, idx // n
    return (gx * level, gy * level, level, level)


def _first_free(size, level, occupied):
    n = size // level
    for i in range(n * n):
        if i not in occupied:
            return i
    return -1


def _depth(grid):
    return grid.bit_length() - 1


def _expected_nodes(size, level, occupied):
    """由占用集合独立推算四叉树存活节点数（解析模型）。

    不变量：内部节点存在 <=> 它覆盖的块内至少有一个已占用槽位；
    于是节点数 = 1 + 4 *（含占用槽位的非槽位级块数）。
    """
    n = size // level
    depth = _depth(n)
    if depth == 0:
        return 1
    split_blocks = 0
    for level_index in range(depth):          # 根为第 0 级
        k = n >> level_index                  # 每块覆盖 k×k 个槽位
        for by in range(1 << level_index):
            for bx in range(1 << level_index):
                hit = False
                for sy in range(k):
                    for sx in range(k):
                        if (by * k + sy) * n + (bx * k + sx) in occupied:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    split_blocks += 1
    return 1 + 4 * split_blocks


def _blocks_along_path(size, level, idx):
    """返回覆盖槽位 idx 的各非槽位级块编号 (level_index, by, bx)。"""
    n = size // level
    depth = _depth(n)
    gx, gy = idx % n, idx // n
    out = []
    for level_index in range(depth):
        k = n >> level_index
        out.append((level_index, gy // k, gx // k))
    return out


def _block_has_occupied(size, level, occupied, block):
    level_index, by, bx = block
    n = size // level
    k = n >> level_index
    return any(
        (by * k + sy) * n + (bx * k + sx) in occupied
        for sy in range(k)
        for sx in range(k)
    )


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or
                ay + ah <= by or by + bh <= ay)


# --------------------------------------------------------------------- #
# 用例
# --------------------------------------------------------------------- #

def test_public_fixture_contract():
    a = DecalAtlas(64, 16)
    assert a.capacity == 16
    assert a.grid == 4
    assert a.nodes() == 1 and a.merges() == 0
    assert a.rect(0) == (0, 0, 16, 16)
    assert a.rect(15) == (48, 48, 16, 16)
    assert a.free(0) is False            # 合法但未占用：返回 False，不抛错
    assert isinstance(a.alloc(), int)


def test_error_classes_are_distinguishable():
    # 图集尺寸非法
    for bad in (0, -8, 2.5, "64", None):
        with pytest.raises(AtlasSizeError):
            DecalAtlas(bad, 16)
    # level / 网格配置非法
    for bad in (0, -16, 3, 7.5, True, None, 8, 4, 5):
        with pytest.raises(AtlasLevelError):
            DecalAtlas(64, bad)
    # 非法槽位
    a = DecalAtlas(64, 16)
    for bad in (99, 16, -1, 3.0, True, None):
        with pytest.raises(InvalidSlotError):
            a.free(bad)
    # 三种错误互为不同类型，且都在 ValueError 体系中
    assert AtlasSizeError is not AtlasLevelError
    assert AtlasLevelError is not InvalidSlotError
    assert AtlasSizeError is not InvalidSlotError
    for cls in (AtlasSizeError, AtlasLevelError, InvalidSlotError):
        assert issubclass(cls, ValueError)


def test_valid_configs_and_capacity():
    for size, level, grid in [
        (64, 16, 4), (64, 32, 2), (64, 64, 1),
        (16, 4, 4), (12, 3, 4), (48, 12, 4), (100, 50, 2),
    ]:
        a = DecalAtlas(size, level)
        assert a.grid == grid
        assert a.capacity == grid * grid
        assert a.nodes() == 1
        assert a.alloc() == 0
        # 满容量解析式：1 + 4 + ... + 4^depth
        depth = _depth(grid)
        full_nodes = (4 ** (depth + 1) - 1) // 3
        while a.alloc() != -1:
            pass
        assert a.count() == a.capacity
        assert a.nodes() == full_nodes
        assert a.alloc() == -1


def test_alloc_matches_bruteforce_and_rects_non_overlapping():
    rng = random.Random(20261206)
    configs = [(64, 16), (64, 32), (64, 64), (48, 12), (24, 12), (12, 3), (16, 4)]
    for size, level in configs:
        for _trial in range(6):
            a = DecalAtlas(size, level)
            occupied = set()
            held = []
            for _step in range(160):
                if not held or rng.random() < 0.62:
                    got = a.alloc()
                    want = _first_free(size, level, occupied)
                    assert got == want
                    if got != -1:
                        held.append(got)
                        occupied.add(got)
                        assert a.rect(got) == _brute_rect(size, level, got)
                        # 与暴力坐标逐分量一致（数值约束 ≤1e-12）
                        for lhs, rhs in zip(a.rect(got), _brute_rect(size, level, got)):
                            assert abs(float(lhs) - float(rhs)) <= 1e-12
                else:
                    idx = rng.choice(held)
                    held.remove(idx)
                    occupied.discard(idx)
                    assert a.free(idx) is True
                    assert a.free(idx) is False   # 幂等
                # 任意时刻节点数满足独立解析模型
                assert a.nodes() == _expected_nodes(size, level, occupied)
                # 已占用矩形互不重叠、完全在画布内
                rects = [a.rect(i)[:4] for i in held]
                for i in range(len(rects)):
                    x, y, w, h = rects[i]
                    assert 0 <= x and 0 <= y and x + w <= size and y + h <= size
                    for j in range(i + 1, len(rects)):
                        assert not _overlap(rects[i], rects[j])


def test_split_and_merge_counts_match_structure_changes():
    rng = random.Random(7)
    for size, level in [(64, 16), (64, 32), (48, 12), (16, 4)]:
        a = DecalAtlas(size, level)
        occupied = set()
        held = []
        for _step in range(200):
            if not held or rng.random() < 0.58:
                before_nodes = a.nodes()
                before_splits = a.split_count()
                got = a.alloc()
                if got == -1:
                    continue
                expected_new_split_blocks = sum(
                    1
                    for block in _blocks_along_path(size, level, got)
                    if not _block_has_occupied(size, level, occupied, block)
                )
                assert a.nodes() - before_nodes == 4 * expected_new_split_blocks
                assert a.split_count() - before_splits == expected_new_split_blocks
                occupied.add(got)
                held.append(got)
            else:
                idx = rng.choice(held)
                held.remove(idx)
                nodes_before = a.nodes()
                merges_before = a.merges()
                assert a.free(idx) is True
                occupied.discard(idx)
                nodes_after = a.nodes()
                # 释放不会分裂，只可能合并；每次合并恰好移除 4 个节点。
                assert (nodes_before - nodes_after) % 4 == 0
                assert a.merges() - merges_before == (nodes_before - nodes_after) // 4
                assert nodes_after == _expected_nodes(size, level, occupied)
            # 解析不变量
            assert a.nodes() == 1 + 4 * (a.split_count() - a.merges())


def test_full_returns_minus_one_without_raising():
    a = DecalAtlas(64, 16)
    ids = [a.alloc() for _ in range(16)]
    assert ids == list(range(16))
    assert a.nodes() == 21                     # 1 + 4 + 16
    assert a.is_full()
    assert a.alloc() == -1 and a.alloc() == -1
    a.free(0)
    assert a.alloc() == 0                      # 释放后可重新分配
    assert a.alloc() == -1


def test_merge_upward_and_counts():
    # 全部占满后逆序释放：4 个象限各合并 1 次，根再合并 1 次
    a = DecalAtlas(64, 16)
    for _ in range(16):
        a.alloc()
    assert a.nodes() == 21
    for i in range(15, -1, -1):
        assert a.free(i) is True
    assert a.nodes() == 1
    assert a.merges() == 5
    assert a.split_count() == 5
    assert a.nodes() == 1 + 4 * (a.split_count() - a.merges())

    # 手算序列：alloc 0,1；free 0 -> 不合并；free 1 -> 象限与根各合并一次
    b = DecalAtlas(64, 16)
    assert b.alloc() == 0 and b.alloc() == 1
    assert b.nodes() == 9
    assert b.free(0) is True
    assert b.merges() == 0
    assert b.free(1) is True
    assert b.merges() == 2
    assert b.nodes() == 1

    # 只有兄弟全空才合并：同一象限的另两个槽位仍占用时不得向上合并
    c = DecalAtlas(64, 16)
    for i in (0, 1, 2, 3):
        c.alloc()
    c.free(1)
    assert c.merges() == 0
    c.free(0)          # 左上象限现在四个槽位全空 -> 合并一次
    assert c.merges() == 1 and c.nodes() == 9
    c.free(2)          # 右上象限 idx3 仍占用 -> 不合并
    assert c.merges() == 1
    c.free(3)          # 右上象限合并 + 根合并
    assert c.merges() == 3 and c.nodes() == 1


def test_determinism():
    def run():
        a = DecalAtlas(64, 16)
        out = [a.alloc() for _ in range(6)]
        a.free(1)
        a.free(3)
        out.append(a.alloc())
        return out, a.nodes(), a.merges(), a.split_count(), a.rects()

    assert run() == run()


def test_ten_thousand_alloc_free_under_600ms():
    a = DecalAtlas(64, 16)
    for _ in range(100):                       # 预热
        i = a.alloc()
        assert a.free(i) is True
    t0 = time.perf_counter()
    for _ in range(10000):
        i = a.alloc()
        assert i >= 0
        assert a.free(i) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.6, f"10000 次 alloc/free 耗时 {elapsed:.3f}s 超过 600ms"
    assert a.nodes() == 1
    # 每周期分配导致 2 次细分、释放导致 2 次合并
    assert a.merges() == 20200


def test_module_exports():
    assert decalatlas.DecalAtlas is DecalAtlas
    assert issubclass(decalatlas.DecalAtlasError, ValueError)
    assert decalatlas.SlotError is InvalidSlotError
    assert decalatlas.BadSlotError is InvalidSlotError
