"""drawindirect 核心 API（初始未实现，仅标准库）。"""


class DrawIndirect:
    def __init__(self, stride):
        """构造"""
        raise NotImplementedError

    def push(self, batch, count):
        """追加"""
        raise NotImplementedError

    def buffer(self):
        """参数缓冲"""
        raise NotImplementedError
