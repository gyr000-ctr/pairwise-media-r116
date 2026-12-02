"""shadersort 核心 API（仅标准库）。

着色器变体分组：位掩码构造变体键、前缀树分组、去重压缩（引用计数）、
按前缀批量删除子树。非法位宽与非法键使用可区分的异常类型。
"""

__all__ = ["ShaderSort", "InvalidBitsError", "InvalidKeyError"]


class InvalidBitsError(ValueError):
    """非法位宽：bits 必须是 >= 1 的整数。"""


class InvalidKeyError(ValueError):
    """非法变体键：必须是 [0, 2**bits) 区间内的整数。"""


class _Node:
    """前缀树节点。叶子节点保存归一化键、引用计数与变体成员。"""

    __slots__ = ("children", "key", "count", "members")

    def __init__(self):
        self.children = {}  # bit (0 或 1) -> _Node
        self.key = None     # 叶子：归一化后的变体键
        self.count = 0      # 叶子：去重压缩的引用计数
        self.members = []   # 叶子：落在该键上的变体名（按插入顺序）


class ShaderSort:
    """按位掩码键对着色器变体做前缀树分组。"""

    def __init__(self, bits):
        if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
            raise InvalidBitsError(
                "非法位宽: bits 必须是 >= 1 的整数, 得到 %r" % (bits,)
            )
        self.bits = bits
        self._mask = (1 << bits) - 1
        self._root = _Node()
        self._nodes = 1  # 前缀树节点总数（含根）

    # ------------------------------------------------------------------
    # 校验与归一化
    # ------------------------------------------------------------------
    def _check_key(self, key):
        if isinstance(key, bool) or not isinstance(key, int):
            raise InvalidKeyError("非法变体键: 键必须是整数, 得到 %r" % (key,))
        if key < 0 or key > self._mask:
            raise InvalidKeyError(
                "非法变体键: 键 %#x 超出 %d 位宽范围" % (key, self.bits)
            )

    def mask(self, key):
        """归一化键：校验后剔除未使用位（高位掩掉）。"""
        self._check_key(key)
        return key & self._mask

    def _check_variants(self, variants):
        items = list(variants)
        if not items:
            raise InvalidKeyError("非法变体: 变体列表为空")
        for item in items:
            try:
                name, key = item
            except (TypeError, ValueError):
                raise InvalidKeyError(
                    "非法变体: 每项必须是 (名称, 键) 对, 得到 %r" % (item,)
                )
            self._check_key(key)
        return items

    # ------------------------------------------------------------------
    # 前缀树
    # ------------------------------------------------------------------
    def _insert(self, root, key, name):
        node = root
        nodes = 0
        for i in range(self.bits - 1, -1, -1):
            bit = (key >> i) & 1
            child = node.children.get(bit)
            if child is None:
                child = _Node()
                node.children[bit] = child
                nodes += 1
            node = child
        node.key = key
        node.count += 1  # 去重压缩：相同键合并为一条，累计引用计数
        node.members.append(name)
        return nodes

    def _build(self, items):
        root = _Node()
        for name, key in items:
            self._insert(root, key & self._mask, name)
        return root

    @staticmethod
    def _leaves(root):
        """按中序（位 0 先于位 1）收集叶子，键升序，结果确定。"""
        out = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node.key is not None:
                out.append(node)
            for bit in sorted(node.children, reverse=True):
                stack.append(node.children[bit])
        return out

    # ------------------------------------------------------------------
    # 分组 API
    # ------------------------------------------------------------------
    def group(self, variants):
        """用前缀树分组：返回 [(归一化键, [变体名...]), ...]，按键升序。

        与按键暴力分组一致；共享前缀的变体落在同一子树。
        不修改传入的 variants。
        """
        items = self._check_variants(variants)
        root = self._build(items)
        return [(leaf.key, list(leaf.members)) for leaf in self._leaves(root)]

    def groups(self, variants):
        """分组数量（去重后的归一化键个数）。"""
        items = self._check_variants(variants)
        root = self._build(items)
        return sum(1 for _ in self._leaves(root))

    def keys(self, variants):
        """去重后的归一化键列表（升序）。"""
        items = self._check_variants(variants)
        root = self._build(items)
        return [leaf.key for leaf in self._leaves(root)]

    def share_prefix(self, a, b):
        """两个键是否共享非空前缀（即落在同一非根子树）。"""
        self._check_key(a)
        self._check_key(b)
        x = (a & self._mask) ^ (b & self._mask)
        common = self.bits if x == 0 else self.bits - x.bit_length()
        return common > 0

    # ------------------------------------------------------------------
    # 去重压缩与子树删除（作用于实例持有的前缀树）
    # ------------------------------------------------------------------
    def insert(self, name, key):
        """向实例前缀树插入一个变体（相同键自动去重并累计引用计数）。"""
        self._check_key(key)
        self._nodes += self._insert(self._root, key & self._mask, name)

    def entries(self):
        """去重压缩后的条目：[(归一化键, 引用计数), ...]，按键升序。"""
        return [(leaf.key, leaf.count) for leaf in self._leaves(self._root)]

    def node_count(self):
        """当前前缀树节点总数（含根）。"""
        return self._nodes

    @staticmethod
    def _subtree_size(node):
        size = 1
        for child in node.children.values():
            size += ShaderSort._subtree_size(child)
        return size

    def delete_prefix(self, prefix, prefix_bits=None):
        """按前缀批量删除子树，返回删除的叶子条目数。

        prefix 为高 prefix_bits 位组成的前缀；prefix_bits 缺省时
        视为完整键（即删除单个键）。删除后裁剪不再含叶子的祖先链，
        节点数与删除后重建一致。
        """
        if prefix_bits is None:
            prefix_bits = self.bits
        if (
            isinstance(prefix_bits, bool)
            or not isinstance(prefix_bits, int)
            or not 0 <= prefix_bits <= self.bits
        ):
            raise InvalidKeyError(
                "非法前缀长度: 必须在 [0, %d] 内, 得到 %r" % (self.bits, prefix_bits)
            )
        if (
            isinstance(prefix, bool)
            or not isinstance(prefix, int)
            or prefix < 0
            or prefix >= (1 << prefix_bits)
        ):
            raise InvalidKeyError(
                "非法前缀: %#x 与长度 %d 不匹配" % (prefix, prefix_bits)
            )

        # 自高位向低位定位目标子树，记录路径用于回溯裁剪
        path = []  # (父节点, 位)
        node = self._root
        for i in range(prefix_bits - 1, -1, -1):
            bit = (prefix >> i) & 1
            child = node.children.get(bit)
            if child is None:
                return 0
            path.append((node, bit))
            node = child

        removed = sum(1 for _ in self._leaves(node))
        self._nodes -= self._subtree_size(node)
        if path:
            parent, bit = path[-1]
            del parent.children[bit]
            # 裁剪变成空枝且非叶子的祖先
            for parent, bit in reversed(path[:-1]):
                node = parent.children[bit]
                if node.key is not None or node.children:
                    break
                del parent.children[bit]
                self._nodes -= 1
        else:
            self._root = _Node()
            self._nodes = 1
        return removed
