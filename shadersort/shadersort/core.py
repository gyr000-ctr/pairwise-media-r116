"""shadersort 核心 API（初始未实现，仅标准库）。"""


class ShaderSort:
    def __init__(self, bits):
        """构造"""
        raise NotImplementedError

    def group(self, variants):
        """分组"""
        raise NotImplementedError

    def mask(self, key):
        """归一化键"""
        raise NotImplementedError
