"""normalquant 核心 API（初始未实现，仅标准库）。"""


class NormalQuant:
    def __init__(self, bits):
        """构造"""
        raise NotImplementedError

    def encode(self, n):
        """编码"""
        raise NotImplementedError

    def decode(self, v):
        """解码"""
        raise NotImplementedError
