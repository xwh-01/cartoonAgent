# v0.4.1 质量与可靠性验收

v0.3 已证明冻结合同可以达到 100% 硬约束通过率，并将平均额外生成成本控制在
4.5 次调用、11,532 token；但盲审结论仍是 `no_clear_improvement`。v0.4 的首次完整
盲测又出现 2 次执行失败、75% 全部硬约束通过率、平均额外 6.88 次调用和 19,287
token，质量结论为 `treatment_worse`。v0.4.1 因此必须同时改善质量、约束、可靠性和成本。

## 成功门槛

| 维度 | 必须满足 |
| --- | ---: |
| 案例覆盖 | 6 个冻结案例，每例至少 3 次成功的交换顺序盲测 |
| 质量 | treatment 胜率 ≥60%，且 treatment wins > baseline wins |
| 顺序偏差 | 一致率 ≥80% |
| 硬约束 | treatment 全部硬约束通过率 ≥90% |
| 执行可靠性 | 失败 trial 数为 0 |
| 调用成本 | 相对单次直写平均额外调用 ≤5 |
| Token 成本 | 相对单次直写平均额外 token ≤15,000 |
| 本地回归 | Ruff、全部 pytest 和确定性 evals 通过 |

`treatment_better` 是所有门槛的合取，不是单独的质量标签。样本覆盖不足、调用失败或
指标缺失时只能报告 `insufficient_evidence`；质量或硬约束退步时报告
`treatment_worse`；其余未全部达标的结果报告 `no_clear_improvement`。

## 可复现性

- 真实评测必须在干净且已提交的 Git revision 上启动。
- 每个 trial 保留 commit SHA、供应商、模型、温度、最大输出 token 和完整生成策略。
- v0.4 对照组与盲审固定使用 `deepseek-v4-flash`、关闭 thinking；v0.4.1 treatment 使用
  当前配置模型（默认 `deepseek-v4-pro`）、同样关闭 thinking。三种角色的实际模型均写入证据。
- 恢复评测时不得更换 revision、模型或生成参数。
- 原始 baseline、treatment、两种请求顺序的盲审、供应商调用元数据、预算、
  `ScenePatch` 与候选选择证据均保留在 trial 文件中。
- 每种顺序都把两篇正文分别送入同一绝对评分器；单篇评分时看不到对手、A/B 标签或展示位置，
  再把两份分数映射回 baseline/treatment。评分器按公开的 6/7/8/9/10 质量锚点使用 0.1 精度，
  合同完整仅是质量评分的前提而非高分本身。单次盲审按预先声明的 0.5 分差归一化；
  交换顺序出现“平局 + 单向胜出”时，
  将两个映射到 treatment 方向的实际分差取平均，并再次应用同一 0.5 门槛。
  只有 treatment 与 baseline 各胜一次才记为顺序反转和 `uncertain`。
- `summary.json` 只聚合原始 trial，不覆盖原始证据。

## 标准命令

```bash
python -m ruff check .
python -m pytest -q
python -m evals.run_eval
python -m evals.live_quality --repetitions 3
```
