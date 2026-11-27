# JABER · 共享偏差下的人机标注顺序质检

**JABER: Sequential Quality Control for Human–AI Data Annotation under Shared Bias**

Fengxu Yang、Minghui Liwang、Yang Lu、Bo Han、Xianbin Wang、Seyyedali Hosseinalipour

已投稿至 *IEEE Transactions on Knowledge and Data Engineering*（TKDE）。[arXiv 预印本](https://arxiv.org/abs/2611.02892) · [论文 PDF](https://arxiv.org/pdf/2611.02892)

## 为什么连续两次复核通过，还值得重新标注？

面对“0.9 和 0.11 哪个更大”这个问题，一份回答给出了错误结论，却附上了更长的解释。如果两位评审者都偏爱详细的回答，他们可能连续两次认可同一个错误。平台需要判断，这两次通过在多大程度上说明答案正确，又在多大程度上源于相同的偏好。

JABER 同时跟踪当前标签的正确性与潜在共享偏差，保留两者之间的统计依赖。它比较各项质检动作及后续决策的期望损失，在预算内决定何时接受标签、继续复核、重新标注、请求仲裁或保留未决。

![JABER 工作流程。右侧示例中，两次复核均通过后，JABER 仍会请求重新标注。](assets/framework.png)

## 复现图 2(b) 的数值结果

这项实验考察一个问题：当平台有机会连续取证时，保留标签正确性与偏差之间的依赖，能改善多少决策？

我们比较 **JABER** 和 **Marginal-Projection**。两者使用相同的观测模型、取证预算和规划步数。后者在每次更新后用各边缘分布的乘积近似联合后验。实验固定两种潜在偏差、取证预算 8、错误惩罚 80 和未决惩罚 20，将最多可继续取证的步数从 1 增至 6。

在项目根目录运行以下命令。Python 3.9.25 已验证，只用标准库。实验在本地枚举观测分支，无需数据下载、GPU 或 API 密钥。

```sh
python reproduce.py
```

| 最多可继续取证的步数 | JABER 期望损失 ↓ | Marginal-Projection 期望损失 ↓ | JABER 相对降幅 |
|---:|---:|---:|---:|
| 1 | 18.434 | 18.434 | 0.00% |
| 2 | 17.889 | 17.889 | 0.00% |
| 3 | 17.379 | 17.541 | 0.93% |
| 4 | 17.197 | 17.583 | 2.02% |
| 5 | 17.174 | 17.858 | 3.86% |
| 6 | 17.143 | 17.985 | 4.51% |

在这一受控设定下，最多 1 或 2 步时，两种策略的损失相同。从第 3 步起，JABER 开始取得更低的平均损失。每行对三个初始标签正确概率（0.50、0.60、0.70）等权平均；相对降幅先按初始概率分别计算，再取平均。

运行后，终端会列出六行结果。逐设定的损失保存在 `results/metrics.csv`，两种方法的逐项比较保存在 `results/contrasts.csv`，汇总与校验结果在 `results/summary.json`。脚本会重新计算每一步的结果，并用随附的六步参考值核对终点。实验参数和无偏差对照见[实验协议](protocol.md)。

## 引用

```bibtex
@misc{yang2026jaber,
  title         = {{JABER}: Sequential Quality Control for Human--AI Data Annotation under Shared Bias},
  author        = {Yang, Fengxu and Liwang, Minghui and Lu, Yang and Han, Bo and Wang, Xianbin and Hosseinalipour, Seyyedali},
  year          = {2026},
  eprint        = {2611.02892},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```
