"""decalatlas 核心 API（初始未实现，仅标准库）。"""


class DecalAtlas:
    def __init__(self, size, level):
        """构造"""
        raise NotImplementedError

    def alloc(self):
        """分配"""
        raise NotImplementedError

    def free(self, idx):
        """释放"""
        raise NotImplementedError
