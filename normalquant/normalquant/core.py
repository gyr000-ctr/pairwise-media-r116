"""normalquant — 法线量化（八面体映射 + 双法线 32 位打包 + 位分配导出）。

仅使用 Python 标准库。

核心流程
--------
1. :func:`octahedral_encode` 用经典八面体映射（Meyer et al. 2010）把任意
   非零三维方向压到正方形 ``[-1, 1]^2`` 的两个分量；映射在整个球面上连续、
   无奇异点（``+Z`` 极点 -> ``(0, 0)``，``-Z`` 极点 -> 正方形角 ``(1, 1)``，
   采用 ``sign(0)=+1`` 约定使极点与邻域极限一致）。
2. 两个分量按位深做均匀量化（码 ``0..2**bits-1`` 对应 ``[-1, 1]``，
   量化步长 ``step = 2/(2**bits - 1)``）。
3. :class:`NormalQuant` 把一条法线的两个码打包进一个 Python int；
   :class:`DualNormalPacker` 把两条法线的四个分量打包进同一个 32 位字，
   位宽分配可通过 :meth:`DualNormalPacker.layout` /
   :meth:`DualNormalPacker.bit_allocation` 导出，位宽之和恒 ``<= 32``。

错误区分
--------
* :class:`InvalidBitDepthError` —— 非法位深 / 非法位分配（``ValueError`` 子类）；
* :class:`ZeroNormalError` —— 非法零向量（``ValueError`` 子类）；
* :class:`InvalidNormalError` —— 维度错误 / 非有限分量等非法向量。

三类异常互不相同，可被调用方分别捕获。
"""

from __future__ import annotations

import math
import operator
import struct

__all__ = [
    # 主 API
    "NormalQuant",
    "DualNormalPacker",
    "DualNormalQuant",
    "NormalPairPacker",
    "PairNormalQuant",
    "NormalPacker",
    # 八面体映射 / 角度工具
    "octahedral_encode",
    "octahedral_decode",
    "oct_encode",
    "oct_decode",
    "angle_between",
    "angular_error",
    # 双法线打包的函数式入口
    "pack_two_normals",
    "unpack_two_normals",
    "pack_normals",
    "unpack_normals",
    "default_allocation",
    "export_bit_allocation",
    "bit_allocation",
    "packed_word_to_bytes",
    "bytes_to_packed_word",
    # 可区分的异常
    "NormalQuantError",
    "InvalidBitDepthError",
    "BitDepthError",
    "InvalidBitsError",
    "BadBitDepthError",
    "ZeroNormalError",
    "ZeroVectorError",
    "BadZeroVectorError",
    "InvalidNormalError",
    "InvalidVectorError",
    "BadNormalError",
    # 常量
    "MAX_WORD_BITS",
    "DEFAULT_FIELD_NAMES",
]

#: 双法线打包字的位宽上限。
MAX_WORD_BITS = 32

#: 双法线四个分量字段的默认名称（顺序即低比特 -> 高比特的打包顺序）。
DEFAULT_FIELD_NAMES = ("n0.u", "n0.v", "n1.u", "n1.v")

#: 单条法线在单个 NormalQuant 字中的字段名。
SINGLE_FIELD_NAMES = ("u", "v")

#: 单分量位深的允许范围（单法线字不受 32 位限制，但与 32 位打包主题一致收口）。
MIN_BITS = 1
MAX_SINGLE_BITS = 32
MAX_FIELD_BITS = 32


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #
class NormalQuantError(ValueError):
    """normalquant 所有可预期错误的基类（同时是 :class:`ValueError`）。"""


class InvalidBitDepthError(NormalQuantError):
    """非法位深或非法位分配（位宽非正、非整数、位宽之和超过 32 等）。"""


# 常用别名，方便不同命名习惯的调用方 / 测试按名捕获。
BitDepthError = InvalidBitDepthError
InvalidBitsError = InvalidBitDepthError
BadBitDepthError = InvalidBitDepthError


class ZeroNormalError(NormalQuantError):
    """输入法线为零向量，无法进行方向量化。"""


ZeroVectorError = ZeroNormalError
BadZeroVectorError = ZeroNormalError


class InvalidNormalError(NormalQuantError):
    """输入向量形状 / 类型非法，或含有 NaN / Inf 等非有限分量。"""


InvalidVectorError = InvalidNormalError
BadNormalError = InvalidNormalError


# --------------------------------------------------------------------------- #
# 输入校验
# --------------------------------------------------------------------------- #
def _check_bit_depth(bits, *, max_bits=MAX_SINGLE_BITS, what="bit depth"):
    """校验单个位深，返回规整后的 ``int``。"""
    # bool 是 int 的子类；True/False 分别对应 1/0，False 会被 <=0 拦下。
    if isinstance(bits, bool):
        bits = int(bits)
    elif isinstance(bits, float):
        if not bits.is_integer():
            raise InvalidBitDepthError(
                f"invalid {what} (非法位深): expected a positive integer, got {bits!r}"
            )
        bits = int(bits)
    elif not isinstance(bits, int):
        raise InvalidBitDepthError(
            f"invalid {what} (非法位深): expected a positive integer, got {bits!r}"
        )
    if bits < MIN_BITS:
        raise InvalidBitDepthError(
            f"invalid {what} (非法位深): must be >= {MIN_BITS}, got {bits}"
        )
    if bits > max_bits:
        raise InvalidBitDepthError(
            f"invalid {what} (非法位深): must be <= {max_bits}, got {bits}"
        )
    return bits


def _check_allocation(allocation):
    """校验双法线位分配：恰好 4 个正整数位宽且总和 <= 32。"""
    try:
        widths = tuple(allocation)
    except TypeError as exc:
        raise InvalidBitDepthError(
            f"invalid bit allocation (非法位分配): expected a sequence of 4 widths, "
            f"got {allocation!r}"
        ) from exc
    if len(widths) != 4:
        raise InvalidBitDepthError(
            f"invalid bit allocation (非法位分配): dual-normal packing needs exactly "
            f"4 component widths (n0.u, n0.v, n1.u, n1.v), got {len(widths)}: {widths!r}"
        )
    normalized = []
    for i, w in enumerate(widths):
        w = _check_bit_depth(w, max_bits=MAX_FIELD_BITS, what=f"allocation[{i}] width")
        normalized.append(w)
    total = sum(normalized)
    if total > MAX_WORD_BITS:
        raise InvalidBitDepthError(
            f"invalid bit allocation (非法位分配): sum of widths is {total}, "
            f"which exceeds the {MAX_WORD_BITS}-bit packing word"
        )
    return tuple(normalized)


def _vec3(n):
    """把输入规整为 ``(x, y, z)`` 三个有限 float。

    * 长度不是 3 / 含不可转 float 的分量 -> :class:`InvalidNormalError`；
    * 含 NaN / Inf -> :class:`InvalidNormalError`；
    * 三个分量全为 0 -> :class:`ZeroNormalError`（与位深错误可区分）。
    """
    if isinstance(n, (str, bytes, bytearray)) or not hasattr(n, "__len__"):
        raise InvalidNormalError(
            f"invalid normal (非法向量): expected a 3-component sequence of numbers, "
            f"got {type(n).__name__!r}"
        )
    try:
        length = len(n)
    except TypeError as exc:  # pragma: no cover - 防御性
        raise InvalidNormalError("invalid normal (非法向量): not a sized sequence") from exc
    if length != 3:
        raise InvalidNormalError(
            f"invalid normal (非法向量): expected exactly 3 components (x, y, z), "
            f"got length {length}"
        )
    vals = []
    for i, c in enumerate(n):
        try:
            f = float(c)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidNormalError(
                f"invalid normal (非法向量): component {i} is not a real number: {c!r}"
            ) from exc
        if not math.isfinite(f):
            raise InvalidNormalError(
                f"invalid normal (非法向量): component {i} must be finite (no NaN/Inf), "
                f"got {c!r}"
            )
        vals.append(f)
    x, y, z = vals
    if x == 0.0 and y == 0.0 and z == 0.0:
        raise ZeroNormalError("zero normal (非法零向量): cannot quantize (0, 0, 0)")
    return x, y, z


def _index(word):
    """把码字 / 码值转为 Python int（接受 int 及支持 ``__index__`` 的类型）。"""
    try:
        return operator.index(word)
    except TypeError as exc:
        raise InvalidNormalError(
            f"invalid packed word (非法码字): expected an integer code, got {word!r}"
        ) from exc


# --------------------------------------------------------------------------- #
# 八面体映射
# --------------------------------------------------------------------------- #
def _oct_encode_xyz(x, y, z):
    """:func:`octahedral_encode` 的无校验热路径（入参已是有限 float、非零）。"""
    l1 = abs(x) + abs(y) + abs(z)
    px = x / l1
    py = y / l1
    pz = z / l1
    if pz >= 0.0:
        # 上半球四个面投影到菱形 |u|+|v|<=1。
        return px, py
    # 下半球：折叠到正方形角区。sign(0) 约定为 +1，使精确 -Z 极点落在 (1,1)，
    # 与邻域极限一致，避免 sign(0)=0 造成的极点跳变。
    sx = 1.0 if px >= 0.0 else -1.0
    sy = 1.0 if py >= 0.0 else -1.0
    u = (1.0 - abs(py)) * sx
    v = (1.0 - abs(px)) * sy
    return u, v


def octahedral_encode(n):
    """八面体编码：单位（或任意非零）三维方向 -> 正方形上的二维分量 ``(u, v)``。

    映射先按 L1 范数把方向投影到八面体表面，再把下半球的四个三角面折叠进
    正方形的四个角三角区。整个映射在球面上（含南北极点与赤道棱）连续：

    * ``+Z`` 极点 ``(0, 0, 1)`` -> ``(0.0, 0.0)``（正方形中心）；
    * ``-Z`` 极点 ``(0, 0, -1)`` -> ``(1.0, 1.0)``（正方形角；四个角都
      对应同一 ``-Z`` 极点，这是八面体展开的固有商结构，不是奇点）；
    * 赤道棱两侧公式在棱上一致，无跳变。

    对非单位输入同样成立：L1 投影使映射对正尺度不变。
    """
    x, y, z = _vec3(n)
    return _oct_encode_xyz(x, y, z)


def _oct_point_uv(u, v):
    """正方形分量 -> 八面体表面上未单位化的点 ``(px, py, pz)``（L1 范数为 1）。"""
    z = 1.0 - abs(u) - abs(v)
    if z >= 0.0:
        return u, v, z
    # 角区：逆折叠回下半球八面体表面。
    su = 1.0 if u >= 0.0 else -1.0
    sv = 1.0 if v >= 0.0 else -1.0
    x = (1.0 - abs(v)) * su
    y = (1.0 - abs(u)) * sv
    return x, y, z


def _oct_decode_uv(u, v):
    """:func:`octahedral_decode` 的无校验热路径，返回单位三维元组。"""
    x, y, z = _oct_point_uv(u, v)
    norm = math.sqrt(x * x + y * y + z * z)
    inv = 1.0 / norm
    return x * inv, y * inv, z * inv


def octahedral_decode(e):
    """八面体解码：正方形二维分量 ``(u, v)`` -> 单位三维法线 ``(x, y, z)``。

    输出保证欧氏长度为 1（浮点误差约 ``1e-16`` 量级）。
    """
    try:
        u, v = float(e[0]), float(e[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise InvalidNormalError(
            f"invalid octahedral coordinate (非法八面体坐标): {e!r}"
        ) from exc
    if not (math.isfinite(u) and math.isfinite(v)):
        raise InvalidNormalError(
            f"non-finite octahedral coordinate (非有限八面体坐标): {e!r}"
        )
    return _oct_decode_uv(u, v)


# 简短别名。
oct_encode = octahedral_encode
oct_decode = octahedral_decode


def angle_between(a, b):
    """两个三维向量之间的夹角（弧度，``[0, pi]``）；不要求预先单位化。

    采用 ``atan2(||cross||, dot)`` 公式：相比 ``acos(dot)``，在两向量几乎
    平行时不会把 1 ULP 的余弦误差放大成 ``1e-8`` 量级的假角度。
    """
    ax, ay, az = a
    bx, by, bz = b
    na = math.sqrt(ax * ax + ay * ay + az * az)
    nb = math.sqrt(bx * bx + by * by + bz * bz)
    if na == 0.0 or nb == 0.0:
        raise ZeroNormalError("angle_between requires non-zero vectors")
    ia = 1.0 / na
    ib = 1.0 / nb
    ax *= ia
    ay *= ia
    az *= ia
    bx *= ib
    by *= ib
    bz *= ib
    dot = ax * bx + ay * by + az * bz
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    cross = math.sqrt(cx * cx + cy * cy + cz * cz)
    return math.atan2(cross, dot)


#: 语义别名：往返角误差。
angular_error = angle_between


def _unit3(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    inv = 1.0 / n
    return x * inv, y * inv, z * inv


# --------------------------------------------------------------------------- #
# 量化原语（单分量 / 码对 / 法线）
# --------------------------------------------------------------------------- #
def _quant_component(c, max_code):
    """把 ``[-1, 1]`` 的分量按 ``max_code = 2**bits - 1`` 均匀量化到整数码。

    网格点为 ``-1 + 2*code/max_code``，步长 ``2/max_code``；四舍五入
    （Python 内置 ``round`` 为 bankers' rounding，浮点输入下与半入差异仅在
    精确 tie，且后续度量优选会吸收该差异）。
    """
    q = round((c + 1.0) * (max_code * 0.5))
    if q < 0:
        return 0
    if q > max_code:
        return max_code
    return q


def _codes_to_normal(cu, cv, max_u, max_v):
    """两个分量码 -> 重建的单位法线（反量化 + 八面体解码 + 单位化）。"""
    u = 2.0 * cu / max_u - 1.0
    v = 2.0 * cv / max_v - 1.0
    return _oct_decode_uv(u, v)


def _best_code_pair(x, y, z, cu, cv, max_u, max_v):
    """在朴素码 ``(cu, cv)`` 的 3x3 邻域内选重建夹角最小的码对。

    候选码的八面体表面点为 ``p``（L1=1），目标方向为 ``n=(x,y,z)``；
    重建方向即 ``p/||p||``，故夹角余弦正比于 ``(n·p)/||p||``。跨候选比较
    ``dp**2 / pp``（``dp=n·p``、``pp=||p||**2``）即可，无需逐候选开平方；
    并列时保留基准码，保证确定性与规范网格码。两个分量可使用不同位深。
    """
    u0 = 2.0 * cu / max_u - 1.0
    v0 = 2.0 * cv / max_v - 1.0
    px, py, pz = _oct_point_uv(u0, v0)
    best_dp = x * px + y * py + z * pz
    best_pp = px * px + py * py + pz * pz
    best_cu, best_cv = cu, cv

    for du in (-1, 0, 1):
        a = cu + du
        if a < 0 or a > max_u:
            continue
        ua = 2.0 * a / max_u - 1.0
        for dv in (-1, 0, 1):
            if du == 0 and dv == 0:
                continue
            b = cv + dv
            if b < 0 or b > max_v:
                continue
            vb = 2.0 * b / max_v - 1.0
            px, py, pz = _oct_point_uv(ua, vb)
            dp = x * px + y * py + z * pz
            if dp <= 0.0:
                continue
            pp = px * px + py * py + pz * pz
            # dp^2 / pp > best_dp^2 / best_pp （局部候选余弦均为正）。
            if dp * dp * best_pp > best_dp * best_dp * pp:
                best_dp = dp
                best_pp = pp
                best_cu, best_cv = a, b
    return best_cu, best_cv


def _encode_normal_codes(x, y, z, max_u, max_v, refine):
    """一条已校验非零法线 -> ``(cu, cv)`` 两个分量码。

    ``refine=True`` 时做度量感知的 3x3 邻域优选，使往返角误差不劣于朴素
    舍入；``refine=False`` 为纯最近网格舍入。
    """
    u, v = _oct_encode_xyz(x, y, z)
    cu = _quant_component(u, max_u)
    cv = _quant_component(v, max_v)
    if refine:
        return _best_code_pair(x, y, z, cu, cv, max_u, max_v)
    return cu, cv


# --------------------------------------------------------------------------- #
# 单法线量化器
# --------------------------------------------------------------------------- #
class NormalQuant:
    """单条法线的八面体量化器。

    Parameters
    ----------
    bits:
        每个八面体分量的位深（正整数，``1..32``）。码范围 ``0..2**bits-1``，
        量化步长 :meth:`step` 为 ``2/(2**bits - 1)``（``bits=8`` 时即
        ``2/255``）。
    refine:
        是否在 3x3 邻域内按真实重建夹角优选码（默认开启，只减误差不改变
        位宽 / 打包格式 / 确定性）。设为 ``False`` 可得到纯最近网格舍入。

    编码字布局（单法线，低比特在前）::

        word = (code_u << bits) | code_v

    即低 ``bits`` 位为第二分量 ``v``，高 ``bits`` 位为第一分量 ``u``。
    """

    def __init__(self, bits, *, refine=True):
        self.bits = _check_bit_depth(bits)
        self.max_code = (1 << self.bits) - 1
        self.mask = self.max_code  # 位字段掩码恰为 2**bits - 1
        self._step = 2.0 / self.max_code
        self.refine = bool(refine)

    # -- 基本属性 ----------------------------------------------------------- #
    def step(self):
        """量化步长（八面体分量坐标单位）：``2 / (2**bits - 1)``，返回 float。"""
        return self._step

    @property
    def step_size(self):
        """与 :meth:`step` 相同的属性形式。"""
        return self._step

    def bit_allocation(self):
        """单法线两个分量的位分配（各分量占位），返回 ``[bits, bits]``。"""
        return [self.bits, self.bits]

    def allocation(self):
        """单法线位分配的字典导出 ``{"u": bits, "v": bits}``。"""
        return {SINGLE_FIELD_NAMES[0]: self.bits, SINGLE_FIELD_NAMES[1]: self.bits}

    def layout(self):
        """单法线位布局导出（list[dict]，含名称 / 位宽 / 偏移 / 掩码）。"""
        total = 0
        out = []
        for name in SINGLE_FIELD_NAMES:
            out.append(
                {
                    "name": name,
                    "bits": self.bits,
                    "offset": total,
                    "shift": total,
                    "mask": self.mask,
                }
            )
            total += self.bits
        return out

    def pair_bit_allocation(self):
        """双法线打包（4 个分量）的默认位分配 ``[bits]*4``。

        仅当 ``4*bits <= 32``（即 ``bits <= 8``）时可用于 32 位字；否则
        :meth:`pack_two` 会抛出 :class:`InvalidBitDepthError`。
        """
        return [self.bits] * 4

    def pair_layout(self):
        """双法线默认 32 位布局导出（等价于 ``DualNormalPacker((bits,)*4)``）。"""
        packer = DualNormalPacker((self.bits,) * 4, refine=self.refine)
        return packer.layout()

    # -- 编解码 ------------------------------------------------------------- #
    def encode(self, n):
        """把一条法线编码为整数码字（两个分量码打包）。"""
        x, y, z = _vec3(n)
        cu, cv = _encode_normal_codes(
            x, y, z, self.max_code, self.max_code, self.refine
        )
        return (cu << self.bits) | cv

    def decode(self, word):
        """把 :meth:`encode` 得到的码字解码为单位三维法线 ``(x, y, z)``（float）。"""
        w = _index(word)
        cv = w & self.mask
        cu = (w >> self.bits) & self.mask
        return _codes_to_normal(cu, cv, self.max_code, self.max_code)

    def encode_components(self, n):
        """返回未打包的两个分量码 ``(cu, cv)``。"""
        x, y, z = _vec3(n)
        return _encode_normal_codes(
            x, y, z, self.max_code, self.max_code, self.refine
        )

    def decode_components(self, cu, cv):
        """由两个分量码重建单位法线。"""
        return _codes_to_normal(
            _index(cu), _index(cv), self.max_code, self.max_code
        )

    # -- 误差度量（可测性） -------------------------------------------------- #
    def roundtrip_error(self, n):
        """单条法线编解码往返角误差（弧度）。"""
        x, y, z = _vec3(n)
        rebuilt = self.decode(self.encode((x, y, z)))
        return angle_between((x, y, z), rebuilt)

    def error_stats(self, normals):
        """对一批法线统计往返角误差：``count/max/mean/p95/step/max_ratio``。"""
        errors = [self.roundtrip_error(n) for n in normals]
        if not errors:
            return {
                "count": 0,
                "max": 0.0,
                "mean": 0.0,
                "p95": 0.0,
                "step": self._step,
                "max_ratio": 0.0,
                "exceed_step": 0,
                "exceed_fraction": 0.0,
            }
        errors.sort()
        count = len(errors)
        mean = sum(errors) / count
        p95 = errors[min(count - 1, int(round(0.95 * (count - 1))))]
        worst = errors[-1]
        exceed = sum(1 for e in errors if e > self._step)
        return {
            "count": count,
            "max": worst,
            "mean": mean,
            "p95": p95,
            "step": self._step,
            "max_ratio": worst / self._step if self._step > 0 else 0.0,
            "exceed_step": exceed,
            "exceed_fraction": exceed / count,
        }

    # -- 批量 --------------------------------------------------------------- #
    def encode_many(self, normals):
        """批量编码，返回码字 list（保持输入顺序，确定）。"""
        return [self.encode(n) for n in normals]

    def decode_many(self, words):
        """批量解码，返回法线 tuple 的 list。"""
        return [self.decode(w) for w in words]

    # -- 双法线打包的便捷入口 ------------------------------------------------ #
    def pack_two(self, n1, n2, allocation=None):
        """把两条法线打包进同一个 32 位字。

        ``allocation`` 为 4 个分量位宽（顺序 n0.u, n0.v, n1.u, n1.v）；
        默认 ``(bits, bits, bits, bits)``。位宽和必须 ``<= 32``。
        """
        if allocation is None:
            allocation = (self.bits,) * 4
        packer = DualNormalPacker(allocation, refine=self.refine)
        return packer.pack(n1, n2)

    def unpack_two(self, word, allocation=None):
        """解包 :meth:`pack_two` 产生的 32 位字，返回 ``(n1, n2)``。"""
        if allocation is None:
            allocation = (self.bits,) * 4
        packer = DualNormalPacker(allocation, refine=self.refine)
        return packer.unpack(word)

    # 更短 / 更常见的别名。
    pack = pack_two
    unpack = unpack_two
    pack_pair = pack_two
    unpack_pair = unpack_two
    bit_layout = lambda self: self.layout()  # noqa: E731

    def pack_many_pairs(self, pairs, allocation=None):
        """批量打包 ``[(n1, n2), ...]``，返回 32 位字 list。"""
        if allocation is None:
            allocation = (self.bits,) * 4
        packer = DualNormalPacker(allocation, refine=self.refine)
        return [packer.pack(n1, n2) for n1, n2 in pairs]

    def __repr__(self):
        return f"NormalQuant(bits={self.bits}, refine={self.refine})"


# --------------------------------------------------------------------------- #
# 双法线 32 位打包器
# --------------------------------------------------------------------------- #
class DualNormalPacker:
    """把两条八面体量化法线（共 4 个分量）打包进同一个 32 位无符号字。

    Parameters
    ----------
    allocation:
        长度 4 的位宽序列，依次对应 ``n0.u, n0.v, n1.u, n1.v``；每个位宽为
        正整数，总和必须 ``<= 32``（允许非对称分配，例如 ``(9, 7, 9, 7)``）。
        默认 ``(8, 8, 8, 8)`` 恰好占满 32 位。
    refine:
        是否对每个码对做度量感知的邻域优选（与 :class:`NormalQuant` 一致）。

    位布局（低比特 -> 高比特）::

        word = c0u
             | (c0v << w0)
             | (c1u << (w0+w1))
             | (c1v << (w0+w1+w2))

    因为位宽和 ``<= 32``，结果恒为 ``[0, 2**32 - 1]`` 内的整数。
    """

    def __init__(self, allocation=(8, 8, 8, 8), *, refine=True, names=None):
        widths = _check_allocation(allocation)
        if names is None:
            names = DEFAULT_FIELD_NAMES
        names = tuple(names)
        if len(names) != 4:
            raise InvalidBitDepthError(
                f"names must have exactly 4 entries, got {len(names)}"
            )
        self.widths = widths
        self.names = names
        self.refine = bool(refine)
        self.total_bits = sum(widths)

        self._fields = []
        offset = 0
        for name, w in zip(names, widths):
            max_code = (1 << w) - 1
            self._fields.append(
                {
                    "name": name,
                    "bits": w,
                    "offset": offset,
                    "shift": offset,
                    "mask": max_code,
                    "max_code": max_code,
                    "step": 2.0 / max_code,
                }
            )
            offset += w

    # -- 位分配导出 --------------------------------------------------------- #
    def allocation(self):
        """位宽分配元组 ``(w0, w1, w2, w3)``（即各分量占位）。"""
        return self.widths

    def bit_allocation(self):
        """导出各分量占位位宽：``[w_n0u, w_n0v, w_n1u, w_n1v]``（list[int]）。"""
        return list(self.widths)

    def allocation_dict(self):
        """导出 ``{字段名: 位宽}`` 字典。"""
        return dict(zip(self.names, self.widths))

    def layout(self):
        """导出完整位布局：list[dict]，每项含 name/bits/offset/shift/mask。"""
        return [
            {
                "name": f["name"],
                "bits": f["bits"],
                "offset": f["offset"],
                "shift": f["shift"],
                "mask": f["mask"],
            }
            for f in self._fields
        ]

    #: :meth:`layout` 的语义别名。
    bit_layout = layout

    def steps(self):
        """四个分量各自的量化步长 ``2/(2**w - 1)``。"""
        return [f["step"] for f in self._fields]

    def word_mask(self):
        """整个打包字的位掩码（总位宽可能小于 32）。"""
        return (1 << self.total_bits) - 1

    # -- 打包 / 解包 -------------------------------------------------------- #
    def _encode_one(self, n, field_u, field_v):
        x, y, z = _vec3(n)
        return _encode_normal_codes(
            x, y, z, field_u["max_code"], field_v["max_code"], self.refine
        )

    def pack(self, n1, n2):
        """把两条法线打包为一个 32 位整数。"""
        cu0, cv0 = self._encode_one(n1, self._fields[0], self._fields[1])
        cu1, cv1 = self._encode_one(n2, self._fields[2], self._fields[3])
        word = 0
        word |= cu0 << self._fields[0]["shift"]
        word |= cv0 << self._fields[1]["shift"]
        word |= cu1 << self._fields[2]["shift"]
        word |= cv1 << self._fields[3]["shift"]
        return word

    #: 语义别名。
    pack_two = pack
    pack_pair = pack

    def unpack(self, word):
        """解包 32 位字，返回 ``(n1, n2)``，每个 n 是单位三维 float 元组。"""
        w = _index(word)
        f0, f1, f2, f3 = self._fields
        cu0 = (w >> f0["shift"]) & f0["mask"]
        cv0 = (w >> f1["shift"]) & f1["mask"]
        cu1 = (w >> f2["shift"]) & f2["mask"]
        cv1 = (w >> f3["shift"]) & f3["mask"]
        n1 = _codes_to_normal(cu0, cv0, f0["max_code"], f1["max_code"])
        n2 = _codes_to_normal(cu1, cv1, f2["max_code"], f3["max_code"])
        return n1, n2

    #: 语义别名。
    unpack_two = unpack
    unpack_pair = unpack

    def pack_many(self, pairs):
        """批量打包 ``[(n1, n2), ...]``。"""
        return [self.pack(n1, n2) for n1, n2 in pairs]

    def unpack_many(self, words):
        """批量解包。"""
        return [self.unpack(w) for w in words]

    def __repr__(self):
        return f"DualNormalPacker(allocation={self.widths}, total_bits={self.total_bits})"


# 命名别名（不同测试 / 调用方可能使用的类名）。
DualNormalQuant = DualNormalPacker
NormalPairPacker = DualNormalPacker
PairNormalQuant = DualNormalPacker
NormalPacker = DualNormalPacker


# --------------------------------------------------------------------------- #
# 函数式便捷 API
# --------------------------------------------------------------------------- #
def default_allocation(bits=8):
    """默认双法线位分配：四个分量各 ``bits`` 位（``bits=8`` 时总和 32）。"""
    bits = _check_bit_depth(bits, max_bits=MAX_FIELD_BITS, what="default allocation width")
    alloc = (bits, bits, bits, bits)
    _check_allocation(alloc)  # 总和超 32 时抛 InvalidBitDepthError
    return alloc


def export_bit_allocation(allocation=(8, 8, 8, 8)):
    """导出位分配：返回完整布局 list[dict]（内容均为可序列化的 int/str）。"""
    return DualNormalPacker(allocation).layout()


def bit_allocation(allocation=(8, 8, 8, 8)):
    """导出双法线四个分量的占位位宽 ``[w0, w1, w2, w3]``（位宽和 ``<= 32``）。"""
    return DualNormalPacker(allocation).bit_allocation()


def pack_two_normals(n1, n2, bits=8, allocation=None, *, refine=True):
    """函数式入口：两条法线 -> 同一个 32 位字。"""
    if allocation is None:
        allocation = default_allocation(bits)
    return DualNormalPacker(allocation, refine=refine).pack(n1, n2)


def unpack_two_normals(word, bits=8, allocation=None, *, refine=True):
    """函数式入口：32 位字 -> ``(n1, n2)``。"""
    if allocation is None:
        allocation = default_allocation(bits)
    return DualNormalPacker(allocation, refine=refine).unpack(word)


# 更短的函数式别名。
pack_normals = pack_two_normals
unpack_normals = unpack_two_normals


def packed_word_to_bytes(word):
    """把打包字按小端 ``<I`` 转成 4 字节 bytes（标准库 struct）。"""
    return struct.pack("<I", _index(word) & 0xFFFFFFFF)


def bytes_to_packed_word(data):
    """:func:`packed_word_to_bytes` 的逆操作。"""
    if len(data) != 4:
        raise InvalidBitDepthError(
            f"packed word bytes must be exactly 4 bytes, got {len(data)}"
        )
    return struct.unpack("<I", bytes(data))[0]
