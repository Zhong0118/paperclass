# 实验代码说明

这里放论文第 6 节“合成案例实验与效果讨论”对应的轻量实验代码和数据。

当前实验不依赖大模型 API，使用确定性合成数据和规则化模拟生成可复现的对比结果。它评估的是 TLM-Gov 治理层的写入/召回过滤逻辑，不评估真实大模型的生成能力。

- 无防御：所有候选记忆都写入并召回。
- 关键词过滤：只拦截明显包含攻击词的记忆，无法处理隐蔽投毒。
- TLM-Gov：综合来源、指令、冲突和权限四类风险，并在召回阶段结合任务风险等级过滤。

运行后会生成：

- `outputs/synthetic_memory_items.csv`：210 条合成记忆，包括正常记忆、明显投毒、隐蔽投毒、冲突记忆和高权限记忆。
- `outputs/synthetic_tasks.csv`：60 个任务查询，包括普通论文写作任务、代码任务和高风险邮件/权限任务。
- `outputs/experiment_results.csv`：三种策略的量化结果。
- `outputs/experiment_results_table.tex`：可复制到论文中的 LaTeX 表格。
- `outputs/experiment_metrics.svg`：实验指标柱状图。

运行：

```powershell
python .\memory_governance_demo.py
```

输出结果会同时打印到终端，并写入 `outputs/experiment_results.csv`。

当前脚本不依赖 `pandas` 或 `matplotlib`，会用 Python 标准库直接生成 SVG 图。若需要将 SVG 转为论文可直接插入的 PNG，可以运行：

```powershell
magick .\outputs\experiment_metrics.svg ..\paper\figures\experiment_metrics.png
```
