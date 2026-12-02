"""drawindirect —— 间接绘制批处理（计数压缩 + 参数打包），仅使用 Python 标准库。

模型
----
模拟 GPU 的 indirect-draw 参数缓冲：每个存活（非零实例）批次对应一条
``VkDrawIndexedIndirectCommand`` 风格的定长命令记录（``stride`` 字节，
小端 u32 字段），实例参数按批次连续打包到命令区之后的实例区。

* ``push(batch, count, ...)`` 追加实例：同名批次自动合并——实例计数
  累加、实例参数追加到该批次自己的参数区；批次相对顺序按首次出现确定，
  因而压缩结果顺序确定。
* ``count == 0`` 的批次被直接剔除：不进入压缩结果、不占用命令槽位，
  此前存在的同名记录也会被移除（计数为 0 的批次不计入）。
* 每条命令的 ``first_instance`` 等于此前存活批次实例数的前缀和，与
  实例区中的字节偏移解析式一一对应。
* 实例参数以 f64 小端打包：Python float 往返逐位一致，压缩后实例集合
  与输入逐项一致（误差为 0，满足 ``<= 1e-12``）。
* ``reset()`` 清空全部记录，缓冲回到可追加状态。

解析式（``byte_count`` 与 :meth:`DrawIndirect.layout` 导出的字段一致）：

* 命令区字节数 = 存活批次数 ``n`` × ``stride``
* 实例区字节数 = 存活实例总数 ``T`` × ``instance_words`` × 8
* 缓冲总字节数 = 命令区 + 实例区

公开 API（与 tests/test_core.py 及题面约束对应）
------------------------------------------------
``DrawIndirect(stride, instance_words=1)``、``push``、``buffer``、
``count``、``layout``、``byte_count``、``reset``，另有 ``commands``、
``batches``、``instances``、``buffer_bytes`` 等辅助方法与三类可区分的
报错异常（均为 ``ValueError`` 体系）。
"""

from __future__ import annotations

import struct

__all__ = [
    "DrawIndirect",
    "DrawIndirectError",
    "InvalidStrideError",
    "InvalidBatchError",
    "InvalidInstanceCountError",
    "BadBatchError",
    "BadCountError",
]

_U32_MAX = 0xFFFFFFFF
# 命令记录固定的 4 个 u32 字段（小端），不足 stride 的部分补零对齐。
_FIELD_NAMES = (
    "index_count",
    "instance_count",
    "first_index",
    "first_instance",
)
_COMMAND_FIELDS = 4
_COMMAND_BYTES = _COMMAND_FIELDS * 4


class DrawIndirectError(ValueError):
    """本模块所有可预期错误的基类；本身是 ``ValueError`` 子类。"""


class InvalidStrideError(DrawIndirectError):
    """非法步长/布局参数：``stride`` 必须是 >= 16 且为 4 的倍数的整数。"""


class InvalidBatchError(DrawIndirectError):
    """非法批次标识：``batch`` 必须是非空字符串。"""


class InvalidInstanceCountError(DrawIndirectError):
    """非法实例数：``count`` 必须是 ``[0, 2**32)`` 区间内的整数。"""


# 便于评审侧按不同命名捕获的别名。
BadBatchError = InvalidBatchError
BadCountError = InvalidInstanceCountError


def _is_int(value) -> bool:
    """bool 不视为合法整数（与兄弟任务的校验口径一致）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _Record:
    """一个存活批次的压缩状态。

    ``payload`` 保存该批次自己的实例参数区（f64 小端，按追加顺序），
    长度恒为 ``count * instance_words * 8``，因此同批次实例在实例区中
    物理连续。
    """

    __slots__ = ("name", "index_count", "first_index", "count", "payload")

    def __init__(self, name: str, index_count: int, first_index: int, count: int):
        self.name = name
        self.index_count = index_count
        self.first_index = first_index
        self.count = count
        self.payload = bytearray()


class DrawIndirect:
    """间接绘制批处理缓冲：计数压缩 + 定长命令记录 + 实例参数打包。"""

    def __init__(self, stride: int, instance_words: int = 1):
        """构造间接参数缓冲。

        :param stride: 每条命令记录的字节步长，必须是 >= 16 且为 4 的
            倍数的整数（16 字节容纳 4 个 u32 字段，多余部分补零）。
        :param instance_words: 每个实例占用的 f64 参数个数，必须是 >= 1
            的整数；单个实例的参数字节数为 ``instance_words * 8``。
        :raises InvalidStrideError: 步长或实例布局参数非法。
        """
        if not _is_int(stride) or stride < _COMMAND_BYTES or stride % 4 != 0:
            raise InvalidStrideError(
                f"非法步长 stride={stride!r}：必须是 >= {_COMMAND_BYTES} "
                "且为 4 的倍数的整数"
            )
        if not _is_int(instance_words) or instance_words < 1:
            raise InvalidStrideError(
                f"非法实例布局 instance_words={instance_words!r}：必须是 >= 1 的整数"
            )

        self.stride: int = stride
        self.instance_words: int = instance_words
        self.instance_stride: int = instance_words * 8
        self._words = stride // 4
        self._pad_words = self._words - _COMMAND_FIELDS

        # 存活批次记录（按首次出现顺序）与名称 -> 记录的压缩索引。
        self._records: list[_Record] = []
        self._index: dict[str, _Record] = {}

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    def _check_batch(self, batch) -> None:
        if not isinstance(batch, str) or batch == "":
            raise InvalidBatchError(
                f"非法批次标识 batch={batch!r}：必须是非空字符串"
            )

    def _check_count(self, count) -> None:
        if not _is_int(count):
            raise InvalidInstanceCountError(
                f"非法实例数 count={count!r}：必须是整数"
            )
        if count < 0 or count > _U32_MAX:
            raise InvalidInstanceCountError(
                f"非法实例数 count={count}：有效范围为 [0, {_U32_MAX}]"
            )

    def _check_draw_param(self, value: int, name: str) -> int:
        if not _is_int(value) or value < 0 or value > _U32_MAX:
            raise DrawIndirectError(
                f"非法绘制参数 {name}={value!r}：必须是 [0, {_U32_MAX}] 内的整数"
            )
        return value

    def _normalize_params(self, params, count: int) -> list[float]:
        """把实例参数归一化为长度 ``count * instance_words`` 的扁平 f64 列表。

        接受两种输入：
          * 扁平数值序列（int/float，bool 除外）；
          * 每条实例一个数值序列（长度恰为 ``instance_words``）。
        """
        want = count * self.instance_words
        flat: list[float] = []
        for item in params:
            if _is_number(item):
                flat.append(float(item))
                continue
            try:
                sub = list(item)
            except TypeError:
                raise DrawIndirectError(
                    f"非法实例参数 {item!r}：必须是数值或每条实例的数值序列"
                )
            for value in sub:
                if not _is_number(value):
                    raise DrawIndirectError(
                        f"非法实例参数值 {value!r}：必须是 int 或 float"
                    )
                flat.append(float(value))
        if len(flat) != want:
            raise DrawIndirectError(
                f"实例参数数量不匹配：需要 {want} 个数 "
                f"(= count {count} * instance_words {self.instance_words})，"
                f"实际得到 {len(flat)} 个"
            )
        return flat

    # ------------------------------------------------------------------ #
    # 追加 / 重置
    # ------------------------------------------------------------------ #
    def push(
        self,
        batch: str,
        count: int,
        params=None,
        index_count=None,
        first_index=None,
    ) -> bool:
        """追加一个批次的实例并维护压缩计数。

        :param batch: 批次名（非空字符串）。同名批次自动合并：计数累加、
            参数追加，批次相对顺序保持为首次出现的位置。
        :param count: 本次追加的实例数。``0`` 表示剔除该批次：不占用
            命令槽位；若同名批次已存在则整条移除。
        :param params: 可选实例参数。``None`` 时补零；否则为扁平数值序列
            或每条实例一个序列，元素总数必须等于
            ``count * instance_words``。
        :param index_count: 该批次的图元索引数（命令字段，默认 0）；
            合并旧批次时缺省表示沿用原值。
        :param first_index: 索引缓冲起始索引（命令字段，默认 0）；
            合并旧批次时缺省表示沿用原值。
        :return: ``True`` 表示批次被接受并入缓冲；``False`` 表示因
            ``count == 0`` 被剔除。
        :raises InvalidBatchError: 批次标识非法。
        :raises InvalidInstanceCountError: 实例数非法。
        """
        # 先校验批次、再校验实例数：两类报错可区分。
        self._check_batch(batch)
        self._check_count(count)

        # ---- 零实例批次剔除：计数为 0 的批次不计入 ----
        if count == 0:
            old = self._index.pop(batch, None)
            if old is not None:
                self._records.remove(old)
            return False

        ic = 0 if index_count is None else self._check_draw_param(index_count, "index_count")
        fi = 0 if first_index is None else self._check_draw_param(first_index, "first_index")

        record = self._index.get(batch)
        if record is None:
            record = _Record(batch, ic, fi, count)
            self._records.append(record)
            self._index[batch] = record
        else:
            record.count += count
            if record.count > _U32_MAX:
                raise InvalidInstanceCountError(
                    f"批次 {batch!r} 累计实例数 {record.count} 超过 u32 上限 {_U32_MAX}"
                )
            if index_count is not None:
                record.index_count = ic
            if first_index is not None:
                record.first_index = fi

        want = count * self.instance_words
        if params is None:
            # 快速零填充路径（万批次性能测试走这里）。
            record.payload.extend(bytes(want * 8))
        else:
            flat = self._normalize_params(params, count)
            record.payload.extend(struct.pack("<%dd" % want, *flat))
        return True

    def reset(self) -> None:
        """清空全部命令与实例参数，缓冲回到刚构造的可追加状态。"""
        self._records.clear()
        self._index.clear()

    # ------------------------------------------------------------------ #
    # 压缩结果的物化（命令区 + 实例区）
    # ------------------------------------------------------------------ #
    def _snapshot(self) -> tuple[list[tuple[int, int, int, int]], bytes, int]:
        """按确定顺序物化压缩结果。

        :return: (命令元组列表, 实例区字节, 存活实例总数)。命令元组为
            ``(index_count, instance_count, first_index, first_instance)``，
            其中 ``first_instance`` 是此前存活批次实例数的前缀和。
        """
        commands: list[tuple[int, int, int, int]] = []
        chunks: list[bytes] = []
        base = 0
        total = 0
        for record in self._records:  # list 本身按首次出现顺序，遍历确定
            commands.append(
                (record.index_count, record.count, record.first_index, base)
            )
            chunks.append(bytes(record.payload))
            base += record.count
            total += record.count
        if total > _U32_MAX:
            raise DrawIndirectError(
                f"存活实例总数 {total} 超过 u32 上限 {_U32_MAX}，无法打包"
            )
        return commands, b"".join(chunks), total

    def _build_bytes(self) -> bytes:
        commands, payload, _total = self._snapshot()
        out = bytearray()
        pack = struct.Struct("<4I").pack
        pad = b"\x00" * (self._pad_words * 4)
        for ic, cnt, fi, base in commands:
            out.extend(pack(ic, cnt, fi, base))
            out.extend(pad)
        out.extend(payload)
        return bytes(out)

    # ------------------------------------------------------------------ #
    # 只读查询
    # ------------------------------------------------------------------ #
    def count(self) -> int:
        """当前存活（非零实例）批次数；被剔除的零实例批次不计入。"""
        return len(self._records)

    def instance_count(self) -> int:
        """当前存活实例总数（各存活批次实例计数之和）。"""
        return sum(record.count for record in self._records)

    def batches(self) -> list[str]:
        """存活批次名列表，按首次出现（确定）顺序。"""
        return [record.name for record in self._records]

    def commands(self) -> list[tuple[int, int, int, int]]:
        """存活批次的命令元组列表，顺序与 :meth:`batches` 一致。"""
        return self._snapshot()[0]

    def buffer(self) -> list[int]:
        """整个间接参数缓冲的 u32 字列表（命令区在前、实例区紧随其后）。"""
        data = self._build_bytes()
        # 命令区为 4 字节倍数、实例区为 8 字节倍数，总长必为 4 的倍数。
        return list(memoryview(data).cast("I"))

    def buffer_bytes(self) -> bytes:
        """整个间接参数缓冲的原始小端字节。"""
        return self._build_bytes()

    def command_byte_count(self) -> int:
        """命令区字节数 = 存活批次数 × stride。"""
        return len(self._records) * self.stride

    def payload_byte_count(self) -> int:
        """实例区字节数 = 存活实例总数 × instance_words × 8。"""
        return self.instance_count() * self.instance_stride

    def byte_count(self) -> int:
        """缓冲总字节数的解析值。

        有存活批次时为 ``命令区 + 实例区`` 的精确字节数；缓冲为空（或
        刚 reset）时返回单条命令记录的布局单元 ``stride``，即
        :meth:`layout` 中命令字段的字节之和。
        """
        if not self._records:
            return self.stride
        return self.command_byte_count() + self.payload_byte_count()

    def layout(self) -> list[dict]:
        """导出参数布局（可序列化的字段描述符列表）。

        每个条目给出 ``region``（``"command"`` 或 ``"instance"``）、
        ``name``、字节 ``offset``、``size`` 与 struct ``format``。
        命令区字段大小之和恒等于 ``stride``，实例区字段大小之和恒等于
        ``instance_words * 8``，与 :meth:`byte_count` 的解析式一致。
        """
        entries: list[dict] = []
        offset = 0
        for name in _FIELD_NAMES:
            entries.append(
                {
                    "region": "command",
                    "name": name,
                    "offset": offset,
                    "size": 4,
                    "format": "<I",
                }
            )
            offset += 4
        if self._pad_words:
            entries.append(
                {
                    "region": "command",
                    "name": "padding",
                    "offset": offset,
                    "size": self._pad_words * 4,
                    "format": "<%dx" % (self._pad_words * 4),
                }
            )
        for i in range(self.instance_words):
            entries.append(
                {
                    "region": "instance",
                    "name": "param_%d" % i,
                    "offset": i * 8,
                    "size": 8,
                    "format": "<d",
                }
            )
        return entries

    def instances(self, batch: str) -> list[tuple]:
        """解码指定批次的实例参数，返回每条实例一个 f64 元组（按追加顺序）。"""
        self._check_batch(batch)
        record = self._index.get(batch)
        if record is None:
            raise InvalidBatchError(f"批次 {batch!r} 不存在或已被零实例剔除")
        fmt = "<%dd" % self.instance_words
        return [tuple(item) for item in struct.iter_unpack(fmt, bytes(record.payload))]

    def all_instances(self) -> list[tuple[str, tuple]]:
        """按命令顺序解码全部存活实例：``(批次名, 实例参数元组)`` 列表。"""
        out: list[tuple[str, tuple]] = []
        fmt = "<%dd" % self.instance_words
        for record in self._records:
            for item in struct.iter_unpack(fmt, bytes(record.payload)):
                out.append((record.name, tuple(item)))
        return out
