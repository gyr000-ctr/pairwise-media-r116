# decalatlas

## 题面（可直接粘贴）

贴花图集（四叉树分配 + 释放合并）。约束：必须用四叉树分配方块槽位，分配结果与暴力首次适配一致（≤1e-12）且不重叠（≤1e-12）；释放后兄弟节点全空必须向上合并（合并次数可测）；图集满时返回 -1 而非抛错；节点数与解析式一致（≤1e-12）；1 万次分配/释放不超过 600 ms；非法图集尺寸与非法槽位可区分报错。 工作目录为仓库内的 decalatlas/。 验收：cd decalatlas && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd decalatlas && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
