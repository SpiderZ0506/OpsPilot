# 事故调查中的工具选择策略

这个实验环境只评估取证过程。给定入口服务、时间范围和工具调用预算，策略需要决定下一步查询哪项服务、使用哪个工具，以及何时结束调查。环境从本地文件读取数据，运行时无需请求语言模型。

## 从合成场景开始

在仓库根目录安装 `requirements.txt` 后运行以下命令。生成器会写入 `eval/harness/scenarios/` 和 `eval/datasets/synthetic_incidents.jsonl`。这些文件可以在本地重新生成。

```bash
python -m eval.harness.synthesize
python -m eval.harness.run_policy_eval --dataset eval/datasets/synthetic_incidents.jsonl --data-dir eval/harness/scenarios --compare
python -m eval.harness.run_split_eval --dataset eval/datasets/synthetic_incidents.jsonl --data-dir eval/harness/scenarios
```

`--compare` 比较固定顺序、仅查询入口服务、拓扑优先、随机策略和最优规划。单独测试某项策略时，可以把 `--compare` 换成 `--policy topology_first`。`--include-trajectories` 会在报告中保留每一步的观测和动作。用 `--output eval/results/policies.json` 可把报告保存到本地。

如已按[部署指南](../../deploy/README.md)准备了自己的录制，可以直接指定对应的事故 ID。下列命令使用默认的 `eval/datasets/incidents.jsonl` 和 `data/incidents/`，需要本地已有匹配的窗口。

```bash
python -m eval.harness.run_policy_eval --incident payment-failure-20261123 --compare
```

## 观测、动作与奖励

- 初始状态只包含入口服务。查询 `topology` 后可以继续调查新发现的服务。其余工具包括 `alerts`、`metrics`、`logs` 和 `changes`。同一服务的同类查询只能执行一次。
- 策略可见剩余预算、已发现的服务、查询状态、证据摘要与工具成本。默认隐藏原始问题、根因标签和评分关键词。
- `evidence_spec` 定义证据单元的类别、服务范围、关键词和权重。工具返回的数据满足这些条件时才增加覆盖率。旧用例可通过 `evidence_required` 声明证据。
- 每步奖励等于新增的加权证据覆盖率，减去调用惩罚和加权工具成本。`stop` 可提前结束，成本为零。默认预算为 6 次，`--call-penalty` 和 `--cost-penalty` 默认分别为 0.05 和 0.02。
- `oracle` 在同一预算和成本下计算最优动作序列，用于估算其他策略还有多少改进空间。`run_split_eval` 按事故 ID 分组，同一事故的不同问法留在同一折。

## 训练 PPO 策略

先生成一组独立的程序化训练场景。`--validate` 用最优规划器检查每个场景。下列命令使用前面生成的合成场景作为测试集，训练集与测试集不能有重叠的事故 ID。

```bash
python -m eval.harness.procedural --count 80 --seed 42 --validate
python -m eval.harness.run_ppo_eval --train-dataset eval/datasets/procedural_incidents.jsonl --train-data-dir eval/harness/scenarios_procedural --test-dataset eval/datasets/synthetic_incidents.jsonl --test-data-dir eval/harness/scenarios --output eval/results/ppo.json
```

`--bc-epochs` 可以先用最优动作做行为克隆，`--compare-scratch` 同时训练不做预训练的策略。固定划分下，`--seeds 0,1,2` 会分别训练多个模型并比较集成策略。需要保留模型时可以用 `--save-model eval/harness/ppo_policy.pt`。

## 自检

```bash
python -m eval.harness.tests.test_incident_env
```

自检在临时目录生成测试数据，覆盖动作约束、证据计分、分组切分、特征编码和短程训练。生成的场景、报告与模型权重均由 Git 忽略。
