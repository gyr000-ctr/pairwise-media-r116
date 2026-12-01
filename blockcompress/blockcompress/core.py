"""blockcompress 核心 API（初始未实现，仅标准库）。"""


class BlockCompress:
    def __init__(self, channels):
        """构造"""
        raise NotImplementedError

    def encode(self, image):
        """编码"""
        raise NotImplementedError

    def decode(self, blocks):
        """解码"""
        raise NotImplementedError
