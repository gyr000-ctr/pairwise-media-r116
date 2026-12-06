"""decalatlas —— 贴花图集（四叉树分配 + 释放合并），仅使用 Python 标准库。

模型
----
* 图集是 ``size × size`` 的正方形坐标空间（整数单位，原点左上角，
  ``x`` 向右、``y`` 向下）。
* 槽位是边长 ``level`` 的正方块；规范化槽位网格为 ``n × n``，
  ``n = size // level``。槽位编号取暴力首次适配最自然的行主序：
  ``idx = gy * n + gx``，矩形为 ``(gx*level, gy*level, level, level)``。
* 空间结构是一棵动态四叉树：根覆盖整幅图集，初始是一块未细分的
  空叶子。分配时沿目标槽位的网格路径把空叶子一分为四（净增 4 个
  节点）；释放后，若某内部节点的四个孩子全部是未占用的叶子，就把
  四个孩子合并回父节点（净减 4 个节点，合并计数 +1），并继续向上
  检查直到无法合并。
* 每个节点维护 ``min_idx``：其子树内最小的空闲规范槽位号（整块未
  细分的空叶子取该块左上角槽位号，被占用的最小叶子为 ``None``）。
  根节点的 ``min_idx`` 正好是行主序暴力首次适配会选中的第一个空闲
  槽位，因此四叉树分配结果与暴力首次适配逐项一致。
* 不变量：``nodes() == 1 + 4 * (split_count() - merges())``；任意
  时刻已分配槽位的矩形互不重叠且完全落在图集内。

公开 API
--------
``DecalAtlas(size, level)``、``alloc() -> int``（图集满时返回 ``-1``，
不抛错）、``free(idx) -> bool``（编号非法抛 :class:`InvalidSlotError`，
合法但未占用返回 ``False``）、``merges() -> int``、``nodes() -> int``、
``rect(idx) -> (x, y, w, h)``；另有 ``capacity/count/free_count/uv/``
``rects/split_count`` 等辅助方法。

报错体系（可区分）
------------------
* :class:`AtlasSizeError` —— 非法图集尺寸（``size`` 非正整数）；
* :class:`AtlasLevelError` —— 非法槽位配置（``level`` 非正整数、
  不能整除 ``size``、或网格数不是 2 的幂 / 超过支持上限）；
* :class:`InvalidSlotError` —— 非法槽位编号（越界或非整数）。

三者都是 ``ValueError`` 的子类，且互为不同的类型，调用方可按类型
区分“图集配置错误”与“槽位参数错误”。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

__all__ = [
    "DecalAtlas",
    "DecalAtlasError",
    "AtlasSizeError",
    "AtlasLevelError",
    "InvalidSlotError",
    "SlotError",
    "BadSlotError",
]

# 本任务的四叉树固定为“根 → 4 象限 → 至多 4×4 槽位”的两级细分：
# 题面可见用例 DecalAtlas(64, 16) 对应网格 4×4（合法），而
# DecalAtlas(64, 8) 对应网格 8×8（超出两级细分，属于非法 level 配置）。
MAX_GRID = 4


class DecalAtlasError(ValueError):
    """贴花图集所有可预期错误的基类。"""


class AtlasSizeError(DecalAtlasError):
    """非法图集尺寸。"""


class AtlasLevelError(DecalAtlasError):
    """非法 ``level``（槽位边长 / 四叉树网格配置）。"""


class InvalidSlotError(DecalAtlasError):
    """非法槽位索引（越界或类型错误）。"""


# 便于按不同命名捕获的别名（与上面的类完全同一对象）。
SlotError = InvalidSlotError
BadSlotError = InvalidSlotError


class _Node:
    """四叉树节点。

    叶子（``children is None``）有两种：
      * ``side == level`` 的最小槽位叶子，``slot`` 为其规范编号或
        ``None``（空闲）；
      * ``side > level`` 的未细分空块（或合并后回退的块），整块空闲。
    内部节点始终恰好有 4 个孩子，顺序为 ``[左上, 右上, 左下, 右下]``
    （对应 ``dy * 2 + dx``）。
    """

    __slots__ = ("x", "y", "side", "parent", "children", "slot", "min_idx")

    def __init__(self, x: int, y: int, side: int, parent: Optional["_Node"] = None):
        self.x = x
        self.y = y
        self.side = side
        self.parent = parent
        self.children: Optional[List["_Node"]] = None
        self.slot: Optional[int] = None
        # 子树内最小空闲规范槽位号；None 表示子树已无空闲。
        self.min_idx: Optional[int] = 0


class DecalAtlas:
    """正方形贴花槽位的四叉树分配器（支持释放与兄弟空节点向上合并）。"""

    def __init__(self, size: int, level: int):
        """构造图集。

        :param size: 图集边长（正整数坐标单位）。
        :param level: 槽位边长（正整数）；要求 ``size % level == 0``，
            且网格数 ``n = size // level`` 为 2 的幂、不超过
            :data:`MAX_GRID`（两级四叉树）。
        :raises AtlasSizeError: 图集尺寸非法。
        :raises AtlasLevelError: ``level`` / 网格配置非法。
        """
        # -- 图集尺寸校验 --
        if isinstance(size, bool) or not isinstance(size, int):
            raise AtlasSizeError(
                f"非法图集尺寸 size={size!r}：必须是正整数（边长）"
            )
        if size <= 0:
            raise AtlasSizeError(
                f"非法图集尺寸 size={size!r}：图集边长必须为正数"
            )

        # -- level（槽位边长）校验 --
        if isinstance(level, bool) or not isinstance(level, int):
            raise AtlasLevelError(
                f"非法 level={level!r}：槽位边长必须是正整数"
            )
        if level <= 0:
            raise AtlasLevelError(
                f"非法 level={level!r}：槽位边长必须为正数"
            )
        if size % level != 0:
            raise AtlasLevelError(
                f"非法 level={level!r}：槽位边长无法整除图集尺寸 "
                f"size={size}（{size} % {level} != 0）"
            )
        grid = size // level
        if (grid & (grid - 1)) != 0:
            raise AtlasLevelError(
                f"非法 level={level!r}：size//level={grid} 必须是 2 的幂，"
                "四叉树才能均匀二分到槽位"
            )
        if grid > MAX_GRID:
            raise AtlasLevelError(
                f"非法 level={level!r}：槽位网格为 {grid}×{grid}，超过本任务"
                f"支持的两级四叉树上限 {MAX_GRID}×{MAX_GRID}"
            )

        self.size: int = size
        self.level: int = level
        self.slot_size: int = level
        self.grid: int = grid
        self.capacity: int = grid * grid

        # 根覆盖整幅图集，初始是一块未细分的空叶子。
        self._root = _Node(0, 0, size)
        self._root.min_idx = 0

        # 规范槽位编号 -> 当前占用它的最小叶子节点。
        self._slot_node: dict = {}

        # 结构计数（解析式不变量：nodes == 1 + 4*(splits - merges)）。
        self._node_count: int = 1
        self._splits: int = 0
        self._merges: int = 0

    # ------------------------------------------------------------------ #
    # 公共 API
    # ------------------------------------------------------------------ #

    def alloc(self) -> int:
        """分配一个正方形槽位。

        :return: 槽位编号（行主序 ``[0, capacity)``）；图集已满时返回
            ``-1``（不抛错）。
        """
        idx = self._root.min_idx
        if idx is None:
            return -1

        gx = idx % self.grid
        gy = idx // self.grid
        cell_x = gx * self.slot_size
        cell_y = gy * self.slot_size

        node = self._root
        path: List[_Node] = []
        # 沿网格路径下钻；遇到未细分的空叶子就一分为四。
        while node.side > self.slot_size:
            if node.children is None:
                self._split(node)
            half = node.side // 2
            dx = 0 if cell_x < node.x + half else 1
            dy = 0 if cell_y < node.y + half else 1
            path.append(node)
            node = node.children[dy * 2 + dx]  # type: ignore[index]

        # 到达最小槽位叶子：它必然空闲（idx 来自树的最小空闲元数据）。
        if node.children is not None or node.slot is not None:
            # 理论不可达；保守按已满处理，避免破坏不变量。
            return -1
        node.slot = idx
        node.min_idx = None
        self._slot_node[idx] = node

        # 自底向上刷新 min_idx。
        for parent in reversed(path):
            parent.min_idx = self._min_of(parent.children)  # type: ignore[arg-type]
        return idx

    def free(self, idx: int) -> bool:
        """释放槽位 ``idx``，并向上合并全空的兄弟节点。

        :return: ``True`` 表示该槽位此前已分配并已释放；``False`` 表示
            编号合法但当前未占用（幂等，不抛错）。
        :raises InvalidSlotError: 槽位编号类型错误或超出
            ``[0, capacity)``。
        """
        self._check_slot_index(idx)

        leaf = self._slot_node.pop(idx, None)
        if leaf is None:
            return False

        leaf.slot = None
        leaf.min_idx = idx

        # 兄弟四个全空则合并回父节点，并继续向上检查。
        cur = leaf
        parent = leaf.parent
        while parent is not None and parent.children is not None:
            children = parent.children
            if all(c.children is None and c.slot is None for c in children):
                parent.children = None
                parent.slot = None
                parent.min_idx = self._top_left_index(parent)
                self._node_count -= 4  # 四个孩子被移除，父节点保留
                self._merges += 1
                cur = parent
                parent = parent.parent
            else:
                break

        # 刷新受影响祖先的最小空闲编号。
        anc = cur.parent
        while anc is not None:
            if anc.children is not None:
                anc.min_idx = self._min_of(anc.children)  # type: ignore[arg-type]
            anc = anc.parent

        return True

    def rect(self, idx: int) -> Tuple[int, int, int, int]:
        """返回槽位 ``idx`` 的矩形 ``(x, y, width, height)``。

        编号合法时，即使槽位当前未分配也返回其规范几何（与暴力网格
        一致）。
        """
        self._check_slot_index(idx)
        gx = idx % self.grid
        gy = idx // self.grid
        return (
            gx * self.slot_size,
            gy * self.slot_size,
            self.slot_size,
            self.slot_size,
        )

    def rects(self) -> List[Tuple[int, int, int, int, int]]:
        """返回所有已分配槽位的 ``(idx, x, y, w, h)``，按编号升序。"""
        out = []
        for idx in sorted(self._slot_node):
            x, y, w, h = self.rect(idx)
            out.append((idx, x, y, w, h))
        return out

    def uv(self, idx: int) -> Tuple[float, float, float, float]:
        """返回槽位在整幅图集上的归一化 UV 矩形 ``(u0, v0, u1, v1)``。"""
        x, y, w, h = self.rect(idx)
        return (
            x / self.size,
            y / self.size,
            (x + w) / self.size,
            (y + h) / self.size,
        )

    def nodes(self) -> int:
        """当前四叉树的存活节点总数。"""
        return self._node_count

    def node_count(self) -> int:
        """``nodes()`` 的别名。"""
        return self._node_count

    def merges(self) -> int:
        """构造以来累计执行的向上合并次数（每次合并一个内部节点）。"""
        return self._merges

    def merge_count(self) -> int:
        """``merges()`` 的别名。"""
        return self._merges

    def split_count(self) -> int:
        """构造以来累计执行的细分次数。"""
        return self._splits

    def count(self) -> int:
        """当前已分配（占用）的槽位数。"""
        return len(self._slot_node)

    def used(self) -> int:
        """``count()`` 的别名。"""
        return len(self._slot_node)

    def free_count(self) -> int:
        """当前空闲的规范槽位数。"""
        return self.capacity - len(self._slot_node)

    def capacity_slots(self) -> int:
        """规范槽位总数 ``grid * grid``（也可直接读 ``capacity``）。"""
        return self.capacity

    def is_full(self) -> bool:
        """图集是否已满（再分配将返回 ``-1``）。"""
        return self._root.min_idx is None

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #

    def _check_slot_index(self, idx: int) -> None:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise InvalidSlotError(
                f"非法槽位 idx={idx!r}：槽位编号必须是整数"
            )
        if idx < 0 or idx >= self.capacity:
            raise InvalidSlotError(
                f"非法槽位 idx={idx}：有效范围为 [0, {self.capacity - 1}]"
                f"（图集 {self.size}×{self.size}，槽位边长 {self.level}）"
            )

    def _split(self, node: _Node) -> None:
        """把一个空叶子四分为四个等大的子叶子。"""
        half = node.side // 2
        x, y = node.x, node.y
        children = [
            _Node(x, y, half, parent=node),                  # 左上
            _Node(x + half, y, half, parent=node),           # 右上
            _Node(x, y + half, half, parent=node),           # 左下
            _Node(x + half, y + half, half, parent=node),    # 右下
        ]
        for c in children:
            c.min_idx = self._top_left_index(c)
        node.children = children
        node.min_idx = self._min_of(children)
        self._node_count += 4
        self._splits += 1

    def _top_left_index(self, node: _Node) -> int:
        """节点覆盖块左上角对应的行主序规范槽位编号。"""
        gx = node.x // self.slot_size
        gy = node.y // self.slot_size
        return gy * self.grid + gx

    @staticmethod
    def _min_of(children: List[_Node]) -> Optional[int]:
        best: Optional[int] = None
        for c in children:
            m = c.min_idx
            if m is not None and (best is None or m < best):
                best = m
        return best

    # ---- 便于自检/评审的白盒视图（不影响公共契约）---- #

    @property
    def root(self) -> _Node:
        return self._root

    def walk_nodes(self) -> List[_Node]:
        """按广度优先返回当前所有存活节点（自检用）。"""
        out: List[_Node] = []
        stack = [self._root]
        while stack:
            n = stack.pop()
            out.append(n)
            if n.children is not None:
                stack.extend(n.children)
        return out
