# Griffin 25m 第4章三臂闭环：`pred`

- 范围：`one_scene_smoke`，1 场景／149 帧对。本预测框协议完整测试覆盖 1043/1043 帧对。
- 原生可见档案：47 场景／7000 帧对；原始官方验证划分在本缓存中覆盖 0/1490 帧对，未在官方验证划分上评分。
- 预测框数：地面 469、空中 510。保留完整共享标注分母，包括没有可用检测链接的真值对。
- 现有相机检测输出 + 双侧姿态；当前代价为共用世界平面上的同类中心距离，不是学习配对打分。
- 预测键只用本侧当前和过去的已保存检测框及姿态。 `no_hist` 不读取跨侧历史；不能据此推断现有检测前端无时序输入。
- 结构分桶：10 帧间隔的有向 2 近邻 Jaccard 变化；有效值中位数 `0.18181818181818182`，等于中位数归低变化，未定义单报并保留在总体。
- 冻结参数：`{"reject_ground_m": 2.0, "reject_aerial_m": 2.0, "lambda_max": 2.0, "eta": 0.5, "tmax": 1.0, "tau": 0.5, "delta": 0.5, "kappa": 1.0, "track_max_gap_s": 0.5, "track_base_m": 1.5, "track_gap_speed_mps": 8.0, "eval_bev_iou": 0.3, "adjacency_lag_frames": 10}`。

## 总体（149 帧对）

| 方法 | TP | FP | FN | 完整GT | Precision | Recall | micro F1 | 平均当前损失（m） | 预算激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_hist` | 418 | 28 | 248 | 666 | 0.937220 | 0.627628 | 0.751799 | 0.000000 | — |
| `fixed_hist` | 418 | 28 | 248 | 666 | 0.937220 | 0.627628 | 0.751799 | 0.000000 | — |
| `budget_hist` | 418 | 28 | 248 | 666 | 0.937220 | 0.627628 | 0.751799 | 0.000000 | 0.000000 |

| 对照（相对基准） | 改对边数 | 改错边数 | Δmicro F1 |
|---|---:|---:|---:|
| `fixed_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_fixed_hist` | 0 | 0 | 0.000000 |

## 低变化（42 帧对）

| 方法 | TP | FP | FN | 完整GT | Precision | Recall | micro F1 | 平均当前损失（m） | 预算激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_hist` | 110 | 8 | 105 | 215 | 0.932203 | 0.511628 | 0.660661 | 0.000000 | — |
| `fixed_hist` | 110 | 8 | 105 | 215 | 0.932203 | 0.511628 | 0.660661 | 0.000000 | — |
| `budget_hist` | 110 | 8 | 105 | 215 | 0.932203 | 0.511628 | 0.660661 | 0.000000 | 0.000000 |

| 对照（相对基准） | 改对边数 | 改错边数 | Δmicro F1 |
|---|---:|---:|---:|
| `fixed_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_fixed_hist` | 0 | 0 | 0.000000 |

## 高变化（41 帧对）

| 方法 | TP | FP | FN | 完整GT | Precision | Recall | micro F1 | 平均当前损失（m） | 预算激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_hist` | 121 | 6 | 67 | 188 | 0.952756 | 0.643617 | 0.768254 | 0.000000 | — |
| `fixed_hist` | 121 | 6 | 67 | 188 | 0.952756 | 0.643617 | 0.768254 | 0.000000 | — |
| `budget_hist` | 121 | 6 | 67 | 188 | 0.952756 | 0.643617 | 0.768254 | 0.000000 | 0.000000 |

| 对照（相对基准） | 改对边数 | 改错边数 | Δmicro F1 |
|---|---:|---:|---:|
| `fixed_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_fixed_hist` | 0 | 0 | 0.000000 |

## 未定义（66 帧对）

| 方法 | TP | FP | FN | 完整GT | Precision | Recall | micro F1 | 平均当前损失（m） | 预算激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_hist` | 187 | 14 | 76 | 263 | 0.930348 | 0.711027 | 0.806034 | 0.000000 | — |
| `fixed_hist` | 187 | 14 | 76 | 263 | 0.930348 | 0.711027 | 0.806034 | 0.000000 | — |
| `budget_hist` | 187 | 14 | 76 | 263 | 0.930348 | 0.711027 | 0.806034 | 0.000000 | 0.000000 |

| 对照（相对基准） | 改对边数 | 改错边数 | Δmicro F1 |
|---|---:|---:|---:|
| `fixed_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_no_hist` | 0 | 0 | 0.000000 |
| `budget_hist_vs_fixed_hist` | 0 | 0 | 0.000000 |

改对 = 新增真边 + 移除假边；改错 = 新增假边 + 移除真边。先加计数再算比值。
预算下调 0/149 帧；实际最大当前损失 0.000000 m，超过 η + 1e−9 的帧数为 0。
固定臂带历史支持、无历史与预算均未选中的假边共 0 个帧-边。同时满足严格传播和抑制条件的独立链 0 条，导出 0 条。

## 运行实际读取的文件

- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/sample.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/scene.json`
- `datasets/griffin_50scenes_25m/griffin-release/vehicle-side/scene_infos.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/sensor.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/calibrated_sensor.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/ego_pose.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/sample_data.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/vehicle-side/v1.0-trainval/sample_annotation.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/sample.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/scene.json`
- `datasets/griffin_50scenes_25m/griffin-release/drone-side/scene_infos.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/sensor.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/calibrated_sensor.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/ego_pose.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/sample_data.json`
- `datasets/griffin_50scenes_25m/griffin-nuscenes/drone-side/v1.0-trainval/sample_annotation.json`
- `runs/TopologyRelations/PersonTopology_MAVREC/official_repro/repos/Griffin_official_api_snapshot/data/split_datas/griffin_50scenes_25m.json`
- `runs/TopologyRelations/PersonTopology_MAVREC/module1_method_agent/predicted_box_protocol_20260711/predicted_box_protocol_full_filtered.jsonl`

逐帧配对见 [frames.jsonl](frames.jsonl)，典型序列见 [propagation_cases.json](propagation_cases.json)，完整指标、输入 SHA256、逐场景及分桶覆盖见 [results.json](results.json)。
