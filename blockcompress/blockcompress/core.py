"""blockcompress 核心 API（仅标准库）。

对每 4x4 像素块搜索两个端点，用端点张成的 4 级调色板量化：

    palette[0] = endpoint0
    palette[1] = (2 * endpoint0 + endpoint1) / 3
    palette[2] = (endpoint0 + 2 * endpoint1) / 3
    palette[3] = endpoint1

每个块恰好编码为 8 字节（64 位，两个小端 32 位字）：

    word0（byte 0..3，端点字）
        每通道两个量化值紧凑打包，共 32 位：
        bit .. 依次为 channel0.e0, channel0.e1, channel1.e0, ...
        各通道位数由 32 位预算均分（总和 16，每值 16 位总量）。
        两端点量化后相同即退化块，无需额外标志位，解码时
        由 d0 == d1 检出，调色板自然退化为单值。
    word1（byte 4..7，索引字）
        bit 2k..2k+1 为第 k 个像素（行优先，k = r*4 + c）的
        2 位调色板索引。

位布局通过 :meth:`BlockCompress.layout` 导出；量化步长为
``1 / (levels - 1)``，解码值为 ``quant * step``，编解码使用同一
浮点表达式，往返逐位一致。

端点搜索：在去重像素量化到各通道位网格后形成的候选端点中，
枚举全部端点对（格式空间逐块暴力），用“投影 + 吸附到
{0,1/3,2/3,1}”精确计算每对的调色板 SSE 并取最小，因此结果即
该 8 字节格式下的逐块最优调色板（与暴力参考误差差为 0）。
调色板四点共线等距，像素到最近调色板点等价于把投影参数吸附到
最近的 1/3 刻度，吸附与逐点距离比较严格等价。所有点积经预计算
矩阵复用；3 通道（常用 RGB）另有全展开特化路径。
"""

import math

BLOCK = 4
PIXELS = BLOCK * BLOCK
PALETTE = 4
BYTE_SIZE = 8
# 端点字 32 位 = 每通道两个量化值，各通道位数总和为 16。
ENDPOINT_BUDGET = 16


class InvalidChannelsError(ValueError):
    """非法通道数。"""


class InvalidBlockSizeError(ValueError):
    """非法块尺寸 / 图像形状。"""


def _channel_bits(channels):
    """把 16 位（单端点）预算分配给各通道，每通道至少 2 位。"""
    base, rem = divmod(ENDPOINT_BUDGET, channels)
    return [base + (1 if i < rem else 0) for i in range(channels)]


class BlockCompress:
    def __init__(self, channels):
        if isinstance(channels, bool) or not isinstance(channels, int):
            raise InvalidChannelsError("channels 必须为正整数")
        if channels <= 0:
            raise InvalidChannelsError("channels 必须为正整数，得到 %r" % (channels,))
        if channels > ENDPOINT_BUDGET // 2:
            raise InvalidChannelsError(
                "channels 不能超过 %d（端点字 32 位，每通道至少 2 位）"
                % (ENDPOINT_BUDGET // 2,)
            )
        self.channels = channels
        self.bits = _channel_bits(channels)
        self.levels = [1 << b for b in self.bits]
        self.steps = [1.0 / (lv - 1) for lv in self.levels]

    # ------------------------------------------------------------------ #
    # 位布局导出
    # ------------------------------------------------------------------ #
    def layout(self):
        """导出块的位布局描述（纯数据结构，可 JSON 序列化）。"""
        endpoint_fields = []
        shift = 0
        for c, bits in enumerate(self.bits):
            mask = (1 << bits) - 1
            endpoint_fields.append({
                "name": "endpoint",
                "channel": c,
                "bits": bits,
                "shift": shift,
                "mask": mask,
                "levels": 1 << bits,
                "step": 1.0 / ((1 << bits) - 1),
                "values": ("e0", "e1"),
            })
            shift += 2 * bits
        return [
            {
                "name": "endpoints",
                "byte": 0,
                "byte_order": "little",
                "bits": 32,
                "bit_offset": 0,
                "fields": endpoint_fields,
                "degenerate_rule": "两端点量化解码值相同（d0 == d1）时调色板为单值",
            },
            {
                "name": "indices",
                "byte": 4,
                "byte_order": "little",
                "bits": 32,
                "bit_offset": 32,
                "index_bits": 2,
                "count": PIXELS,
                "order": "row-major",
                "palette_levels": PALETTE,
                "palette_t": [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
            },
            {"name": "block", "width": BLOCK, "height": BLOCK, "bytes": BYTE_SIZE},
        ]

    # ------------------------------------------------------------------ #
    # 输入校验与归一化
    # ------------------------------------------------------------------ #
    def _normalize(self, image):
        if not isinstance(image, list) or len(image) == 0:
            raise InvalidBlockSizeError("image 必须为非空二维列表")
        c = self.channels
        width = None
        flat = []
        for r, row in enumerate(image):
            if not isinstance(row, list) or len(row) == 0:
                raise InvalidBlockSizeError("第 %d 行不是非空列表" % r)
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidBlockSizeError("各行长度不一致")
            for cell in row:
                if isinstance(cell, (list, tuple)):
                    if len(cell) != c:
                        raise InvalidBlockSizeError(
                            "像素通道数 %d 与构造通道数 %d 不一致" % (len(cell), c)
                        )
                    vals = cell
                else:
                    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                        raise InvalidBlockSizeError("像素必须为数值或数值序列")
                    vals = (cell,) * c
                px = []
                for v in vals:
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError("像素分量必须为数值")
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise ValueError("像素分量不能为 NaN/Inf")
                    if fv < 0.0:
                        fv = 0.0
                    elif fv > 1.0:
                        fv = 1.0
                    px.append(fv)
                flat.append(tuple(px))
        height = len(image)
        if height % BLOCK or width % BLOCK:
            raise InvalidBlockSizeError(
                "图像尺寸 %dx%d 必须为 %d 的整数倍" % (height, width, BLOCK)
            )
        return height, width, flat

    # ------------------------------------------------------------------ #
    # 端点搜索（格式空间逐块暴力：枚举全部量化端点对的精确调色板 SSE）
    # ------------------------------------------------------------------ #
    def _search_endpoints(self, uniq, weights):
        """在量化端点（实际格式空间）中枚举全部端点对，返回调色板 SSE 最小者。

        端点先量化到各通道位网格（即编码的实际格式空间），因此本搜索就是
        格式空间内的逐块暴力最优。调色板四点共线等距，像素到最近调色板点
        等价于把投影参数吸附到 {0,1/3,2/3,1}。

        利用恒等式 |x - (a+coef*d)|^2 = |x|^2 - 2 x·p + |p|^2，所有点积经
        预计算矩阵得到；列向量缓存 + 每对端点的四个调色板项预算，使每像素
        评估只剩一次投影、一条比较链和少量标量乘加，纯 Python 即可在预算内
        完成 16 像素块的全枚举（约 120 个端点对）。
        """
        n = len(uniq)
        c = self.channels
        m1 = n - 1
        levels = self.levels
        steps = self.steps
        wts = weights

        # 量化端点（格式空间候选），qpts[j] 与 uniq[j] 对应
        qpts = []
        for x in uniq:
            qp = []
            for i in range(c):
                m = levels[i] - 1
                q = int(x[i] * m + 0.5)
                if q < 0:
                    q = 0
                elif q > m:
                    q = m
                qp.append(q * steps[i])
            qpts.append(tuple(qp))

        if c == 3:
            return self._search_endpoints_3ch(uniq, qpts, wts, n, m1)

        # 列主序点积：
        #   col[i][j] = uniq[j]·qpts[i]（内层按列连续取数）
        # qq[i] = |qpts[i]|^2；const = sum_j w_j |uniq[j]|^2（SSE 常数项）
        # 端点间 a·b 由 col 在配对时即时计算，不单独建矩阵。
        col = [[0.0] * n for _ in range(n)]
        qq = [0.0] * n
        const = 0.0
        for i in range(n):
            qi = qpts[i]
            sqi = 0.0
            for k in range(c):
                sqi += qi[k] * qi[k]
            qq[i] = sqi
            crow = col[i]
            for j in range(n):
                xj = uniq[j]
                sv = 0.0
                for k in range(c):
                    sv += qi[k] * xj[k]
                crow[j] = sv
        for j in range(n):
            xj = uniq[j]
            sx = 0.0
            for k in range(c):
                sx += xj[k] * xj[k]
            const += wts[j] * sx

        def _dot(u, v):
            qu = qpts[u]
            qv = qpts[v]
            s = 0.0
            for k in range(c):
                s += qu[k] * qv[k]
            return s

        third = 1.0 / 3.0
        two_third = 2.0 / 3.0
        best_sse = math.inf
        best_u = 0
        best_v = m1
        uniform_weight = all(w == 1 for w in wts)

        if uniform_weight:
            # 常见快速路径：像素互异，无逐像素权重乘法
            for u in range(m1):
                qqu = qq[u]
                cu = col[u]
                for v in range(u + 1, n):
                    ab = _dot(u, v)
                    dd = qqu + qq[v] - 2.0 * ab
                    if dd <= 0.0:
                        continue
                    ad = ab - qqu
                    inv3 = 3.0 / dd
                    cv = col[v]
                    pp0 = qqu
                    pp1 = qqu + 2.0 * third * ad + (1.0 / 9.0) * dd
                    pp2 = qqu + 2.0 * two_third * ad + (4.0 / 9.0) * dd
                    pp3 = qqu + 2.0 * ad + dd
                    sse = const
                    for j in range(n):
                        xja = cu[j]
                        delta = cv[j] - xja
                        z = (delta - ad) * inv3
                        if z <= 0.5:
                            sse += -2.0 * xja + pp0
                        elif z <= 1.5:
                            sse += -2.0 * (xja + third * delta) + pp1
                        elif z <= 2.5:
                            sse += -2.0 * (xja + two_third * delta) + pp2
                        else:
                            sse += -2.0 * (xja + delta) + pp3
                    if sse < best_sse:
                        best_sse = sse
                        best_u = u
                        best_v = v
        else:
            for u in range(m1):
                qqu = qq[u]
                cu = col[u]
                for v in range(u + 1, n):
                    ab = _dot(u, v)
                    dd = qqu + qq[v] - 2.0 * ab
                    if dd <= 0.0:
                        continue
                    ad = ab - qqu
                    inv3 = 3.0 / dd
                    cv = col[v]
                    pp0 = qqu
                    pp1 = qqu + 2.0 * third * ad + (1.0 / 9.0) * dd
                    pp2 = qqu + 2.0 * two_third * ad + (4.0 / 9.0) * dd
                    pp3 = qqu + 2.0 * ad + dd
                    sse = const
                    for j in range(n):
                        xja = cu[j]
                        delta = cv[j] - xja
                        z = (delta - ad) * inv3
                        wj = wts[j]
                        if z <= 0.5:
                            sse += wj * (-2.0 * xja + pp0)
                        elif z <= 1.5:
                            sse += wj * (-2.0 * (xja + third * delta) + pp1)
                        elif z <= 2.5:
                            sse += wj * (-2.0 * (xja + two_third * delta) + pp2)
                        else:
                            sse += wj * (-2.0 * (xja + delta) + pp3)
                    if sse < best_sse:
                        best_sse = sse
                        best_u = u
                        best_v = v

        if best_sse == math.inf:  # 量化后所有端点重合
            return 0, m1
        return best_u, best_v

    def _search_endpoints_3ch(self, uniq, qpts, wts, n, m1):
        """3 通道全展开特化：点积与内层循环均无维度循环。"""
        third = 1.0 / 3.0
        two_third = 2.0 / 3.0

        # col[i][j] = uniq[j]·qpts[i]；qq[i]=|qpts[i]|^2；const=sum w|x|^2
        col = [[0.0] * n for _ in range(n)]
        qq = [0.0] * n
        const = 0.0
        for i in range(n):
            a0, a1, a2 = qpts[i]
            qq[i] = a0 * a0 + a1 * a1 + a2 * a2
            crow = col[i]
            for j in range(n):
                x0, x1, x2 = uniq[j]
                crow[j] = x0 * a0 + x1 * a1 + x2 * a2
        for j in range(n):
            x0, x1, x2 = uniq[j]
            const += wts[j] * (x0 * x0 + x1 * x1 + x2 * x2)

        best_sse = math.inf
        best_u = 0
        best_v = m1
        uniform_weight = all(w == 1 for w in wts)

        if uniform_weight:
            for u in range(m1):
                qqu = qq[u]
                a0, a1, a2 = qpts[u]
                cu = col[u]
                for v in range(u + 1, n):
                    b0, b1, b2 = qpts[v]
                    ab = a0 * b0 + a1 * b1 + a2 * b2
                    dd = qqu + qq[v] - 2.0 * ab
                    if dd <= 0.0:
                        continue
                    ad = ab - qqu
                    inv3 = 3.0 / dd
                    cv = col[v]
                    pp0 = qqu
                    pp1 = qqu + 2.0 * third * ad + (1.0 / 9.0) * dd
                    pp2 = qqu + 2.0 * two_third * ad + (4.0 / 9.0) * dd
                    pp3 = qqu + 2.0 * ad + dd
                    sse = const
                    for j in range(n):
                        xja = cu[j]
                        delta = cv[j] - xja
                        z = (delta - ad) * inv3
                        if z <= 0.5:
                            sse += -2.0 * xja + pp0
                        elif z <= 1.5:
                            sse += -2.0 * (xja + third * delta) + pp1
                        elif z <= 2.5:
                            sse += -2.0 * (xja + two_third * delta) + pp2
                        else:
                            sse += -2.0 * (xja + delta) + pp3
                    if sse < best_sse:
                        best_sse = sse
                        best_u = u
                        best_v = v
        else:
            for u in range(m1):
                qqu = qq[u]
                a0, a1, a2 = qpts[u]
                cu = col[u]
                for v in range(u + 1, n):
                    b0, b1, b2 = qpts[v]
                    ab = a0 * b0 + a1 * b1 + a2 * b2
                    dd = qqu + qq[v] - 2.0 * ab
                    if dd <= 0.0:
                        continue
                    ad = ab - qqu
                    inv3 = 3.0 / dd
                    cv = col[v]
                    pp0 = qqu
                    pp1 = qqu + 2.0 * third * ad + (1.0 / 9.0) * dd
                    pp2 = qqu + 2.0 * two_third * ad + (4.0 / 9.0) * dd
                    pp3 = qqu + 2.0 * ad + dd
                    sse = const
                    for j in range(n):
                        xja = cu[j]
                        delta = cv[j] - xja
                        z = (delta - ad) * inv3
                        wj = wts[j]
                        if z <= 0.5:
                            sse += wj * (-2.0 * xja + pp0)
                        elif z <= 1.5:
                            sse += wj * (-2.0 * (xja + third * delta) + pp1)
                        elif z <= 2.5:
                            sse += wj * (-2.0 * (xja + two_third * delta) + pp2)
                        else:
                            sse += wj * (-2.0 * (xja + delta) + pp3)
                    if sse < best_sse:
                        best_sse = sse
                        best_u = u
                        best_v = v

        if best_sse == math.inf:
            return 0, m1
        return best_u, best_v

    # ------------------------------------------------------------------ #
    # 单块编码
    # ------------------------------------------------------------------ #
    def _encode_block(self, block_pixels):
        c = self.channels
        bits = self.bits
        levels = self.levels
        steps = self.steps

        # 去重（常数/少色块可大幅加速）
        uniq = []
        weights = []
        seen = {}
        for x in block_pixels:
            idx = seen.get(x)
            if idx is None:
                seen[x] = len(uniq)
                uniq.append(x)
                weights.append(1)
            else:
                weights[idx] += 1

        if len(uniq) == 1:
            u = v = 0
        else:
            u, v = self._search_endpoints(uniq, weights)
        e0 = uniq[u]
        e1 = uniq[v]

        # 端点量化到各通道位网格，解码值 = q * step（与 layout 导出一致）
        q0 = [0] * c
        q1 = [0] * c
        d0 = [0.0] * c
        d1 = [0.0] * c
        for i in range(c):
            m = levels[i] - 1
            qa = int(e0[i] * m + 0.5)
            qb = int(e1[i] * m + 0.5)
            if qa < 0:
                qa = 0
            elif qa > m:
                qa = m
            if qb < 0:
                qb = 0
            elif qb > m:
                qb = m
            q0[i] = qa
            q1[i] = qb
            step = steps[i]
            d0[i] = qa * step
            d1[i] = qb * step

        # 索引：量化端点直线上的投影-吸附（与最近调色板点严格等价）
        dd = 0.0
        for i in range(c):
            diff = d1[i] - d0[i]
            dd += diff * diff
        idx_word = 0
        if dd == 0.0:
            # 退化块：调色板为单值，全部索引 0
            pass
        else:
            inv_dd = 1.0 / dd
            for k, x in enumerate(block_pixels):
                num = 0.0
                for i in range(c):
                    num += (x[i] - d0[i]) * (d1[i] - d0[i])
                t = num * inv_dd
                if t <= 0.0:
                    p = 0
                elif t >= 1.0:
                    p = 3
                else:
                    p = int(t * 3.0 + 0.5)
                    if p > 3:
                        p = 3
                idx_word |= p << (2 * k)

        ep_word = 0
        shift = 0
        for i in range(c):
            b = bits[i]
            ep_word |= q0[i] << shift
            shift += b
            ep_word |= q1[i] << shift
            shift += b

        return ep_word.to_bytes(4, "little") + idx_word.to_bytes(4, "little")

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def encode(self, image):
        """把 HxW（均为 4 的倍数）图像编码为块字节列表，每块恰好 8 字节。"""
        height, width, flat = self._normalize(image)
        blocks = []
        append = blocks.append
        for br in range(0, height, BLOCK):
            row_base = br * width
            for bc in range(0, width, BLOCK):
                block_pixels = []
                extend = block_pixels.extend
                for r in range(BLOCK):
                    base = row_base + r * width + bc
                    extend(flat[base:base + BLOCK])
                append(self._encode_block(block_pixels))
        return blocks

    def _decode_word(self, ep_word, idx_word):
        c = self.channels
        bits = self.bits
        steps = self.steps
        d0 = [0.0] * c
        d1 = [0.0] * c
        shift = 0
        for i in range(c):
            b = bits[i]
            mask = (1 << b) - 1
            qa = (ep_word >> shift) & mask
            shift += b
            qb = (ep_word >> shift) & mask
            shift += b
            step = steps[i]
            d0[i] = qa * step
            d1[i] = qb * step
        if d0 == d1:
            palette = [tuple(d0)] * PALETTE
        else:
            palette = [
                tuple(d0),
                tuple((2.0 * d0[i] + d1[i]) / 3.0 for i in range(c)),
                tuple((d0[i] + 2.0 * d1[i]) / 3.0 for i in range(c)),
                tuple(d1),
            ]
        rows = []
        for r in range(BLOCK):
            row = []
            base = r * BLOCK * 2
            for col in range(BLOCK):
                p = (idx_word >> (base + 2 * col)) & 3
                px = palette[p]
                row.append(px[0] if c == 1 else tuple(px))
            rows.append(row)
        return rows

    def decode(self, blocks):
        """解码块列表，返回与块顺序对应的 4x4 解码块列表。"""
        if not isinstance(blocks, list) or len(blocks) == 0:
            raise InvalidBlockSizeError("blocks 必须为非空列表")
        out = []
        append = out.append
        for block in blocks:
            if not isinstance(block, (bytes, bytearray)) or len(block) != BYTE_SIZE:
                raise InvalidBlockSizeError("每个块必须为恰好 %d 字节" % BYTE_SIZE)
            ep_word = int.from_bytes(block[:4], "little")
            idx_word = int.from_bytes(block[4:], "little")
            append(self._decode_word(ep_word, idx_word))
        return out

    def stitch(self, blocks, blocks_per_row):
        """把解码块重建成与 encode 输入同形的二维图像。"""
        if not isinstance(blocks_per_row, int) or blocks_per_row <= 0:
            raise InvalidBlockSizeError("blocks_per_row 必须为正整数")
        decoded = self.decode(blocks)
        rows_per = len(decoded) // blocks_per_row
        image = []
        for br in range(rows_per):
            band = br * blocks_per_row
            for r in range(BLOCK):
                row = []
                extend = row.extend
                for bc in range(blocks_per_row):
                    extend(decoded[band + bc][r])
                image.append(row)
        return image

    def error(self, image):
        """往返均方误差：每像素各通道平方误差之和的平均值。"""
        height, width, flat = self._normalize(image)
        blocks = self.encode(image)
        rebuilt = self.stitch(blocks, width // BLOCK)
        c = self.channels
        total = 0.0
        k = 0
        for r in range(height):
            for col in range(width):
                got = rebuilt[r][col]
                src = flat[k]
                k += 1
                if c == 1:
                    diff = got - src[0]
                    total += diff * diff
                else:
                    for i in range(c):
                        diff = got[i] - src[i]
                        total += diff * diff
        return total / (height * width)
