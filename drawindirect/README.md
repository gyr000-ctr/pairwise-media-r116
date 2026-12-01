# drawindirect

## 题面（可直接粘贴）

间接绘制批处理（计数压缩 + 参数打包）。约束：必须把实例参数压缩进间接参数缓冲并维护计数，压缩后实例集合与输入逐项一致（≤1e-12）且顺序确定；零实例批次必须被剔除（计数为 0 的批次不计入，可测）；参数布局可导出且字节数与解析式一致（≤1e-12）；缓冲必须支持追加与重置；1 万批次不超过 500 ms；非法批次数与非法实例数可区分报错。 工作目录为仓库内的 drawindirect/。 验收：cd drawindirect && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd drawindirect && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
