# Griffin 25m：第4章预算历史三臂闭环

在仓库根目录运行。使用 Python 3.12 和 [requirements.txt](requirements.txt) 中的 NumPy／SciPy。不读取模型权重、不训练、不调用检测或打分模型，不使用旧 P01 实现。

```bash
E=experiments_real/ch4_budget_history
# 使用已安装上述两个依赖的 Python：
OPENBLAS_NUM_THREADS=1 python -I -B "$E/test_experiment.py"
OPENBLAS_NUM_THREADS=1 python -I -B "$E/run_experiment.py" --scene Town03-002 --key_mode pred --out-dir "$E/results/smoke_pred"
OPENBLAS_NUM_THREADS=1 python -I -B "$E/run_experiment.py" --key_mode pred   --out-dir "$E/results/test_pred"
OPENBLAS_NUM_THREADS=1 python -I -B "$E/run_experiment.py" --key_mode oracle --out-dir "$E/results/test_oracle"
```

`--out-dir` 必须是未存在的目录。若目录已有结果，复跑时改用新目录。`--scene` 只作单场景冒烟；省略即跑完既有预测框协议的 7 个测试场景。两种键模式各自产生 JSON、Markdown、逐帧 JSONL 和用于绘图的序列 JSON。

**输入与范围。** 读取已保存的双侧相机检测框 `predicted_box_protocol_full_filtered.jsonl`，以及两侧 Griffin 25m 原生场景清单和转换版的帧、姿态、标定、标注表。现存学习配对导出只含旧解码选中的边，不能用来重建完整候选图。这里复用检测框而不复现旧学习打分器：把两侧 LiDAR 约定下的预测框几何中心转到同一场景世界坐标，对所有同预测类别端点对取世界平面距离，单位为米；两侧各以 2 m 拒配。`CAM_FRONT`／`CAM_BOTTOM` 文件名仅用于对应原生帧号；不是声称检测器只用了这两个相机。官方检测验证划分另列覆盖，不和本协议测试集混称。

**三臂。** `no_hist` 仅对当帧做联合拒配；两个历史臂跨场景各自清空，从同样的检测与代价独立闭环。`pred` 仅以同侧预测框和姿态产生不复用的轨迹键：3D 中心恒速外推，距离门 1.5 m + 8 m/s × 距上次观测时间，0.6 归一化距离 + 0.4（1−投影 BEV IoU），同类联合拒配分配，最多保留 0.5 s。`oracle` 用本侧一对一真值链接作局部键，不把跨侧真值边直接送入分配。默认历史参数 `tmax=1 s, tau=0.5 s, delta=0.5 m, kappa=1 m, lambda_max=2 m, eta=0.5 m` 为实跑前给定的固定设置，未用测试成绩调参。浮点分配以缓存端点顺序进 SciPy；零收益边拒配，其余精确并列随固定 SciPy 版本决定，不冒称原稿的精确字典序解码。

**评价。** 双侧标注身份集合取交作为完整共享分母。各侧以同类、旋转 BEV IoU ≥ 0.30 连接预测与本侧 GT，先最大化合格链接数，再最大化 IoU 总和；没有可恢复检测对的共享身份照计 FN，无评价链接的已选边计 FP。逐帧计数先求和再算 micro F1。按末帧归属，比较前 10 帧与当前帧共同出现于双侧的标注身份，在该固定子集上作三维有向 2 近邻 Jaccard 变化；少于 4 个对象、近邻截断并列或无前帧定义时不分桶，但保留在总体与未定义组。其余按有效值中位数切分，等于中位数归低变化。分桶不参与解码。

**传播样例。** 要求固定臂当前选中、无历史与预算臂都未选、且有历史支持的假边；溯源至一次已被独立评价为错的旧刷新。同时要求该帧两臂冻结支持相同、预算实际降权且预算臂 FP+FN 更少。按实际时序去重，最多导出 5 条，不足不补。`frames.jsonl` 的配对索引指向本帧相应侧的 `targets` 数组；`written_us` 与 `origin_edge` 指向同场景历史刷新帧及当时的端点索引。
