# blockcompress

## 题面（可直接粘贴）

块压缩（端点搜索 + 调色板索引）。约束：必须对每 4x4 块搜索两个端点并用 4 级调色板量化，压缩后解码与逐块暴力最优调色板的误差差 ≤10%；每块必须恰好输出 8 字节且位布局可导出（≤1e-12）；端点退化（两色相同）时必须仍可解码且误差为单值误差（可测）；解码往返误差单调随块数下降；1 万块不超过 700 ms；非法块尺寸与非法通道数可区分报错。 工作目录为仓库内的 blockcompress/。 验收：cd blockcompress && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd blockcompress && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
