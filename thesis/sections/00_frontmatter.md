# 基于空地协同的跨视角多目标一致性对齐方法研究

作者：任姜毓。学校：西北工业大学。指导教师：魏倩茹。

## 摘 要

在城市道路上，地面车辆能观察附近的交通情况，但视线易受大型车辆和建筑物遮挡；无人机从上方观察，可以补充地面视野。要把两端的观测结合起来，首先需要判断哪些检测结果指向同一辆车。本文以空中和地面分别检测到的车辆位置与类别为基本输入，在有同步图像时加入外观信息，推理时不输入跨视角身份标注，找出同一时刻两端观测到的同一辆车，并允许单侧目标保持未配对。研究主要解决两个问题：一是两端报告的位置整体错开后，怎样在同一帧中准确配对；二是车辆短暂漏检或跟踪编号互换时，怎样利用历史记录帮助配对，同时避免旧错误影响后续判断。

针对单帧配对问题，本文提出一种结合位置与外观信息的方法。同一侧车辆间的水平距离不随整体平移或旋转而改变，方法据此估计两端位置偏差并检验校正是否可靠；有同步图像时，再利用预训练视觉模型比较车辆外观，辅助区分位置接近的候选车辆。在 Griffin-25m 测试集重度模拟偏移下，直接按距离匹配的配对 F1 降至 8.06%，本文仅用位置校准即可恢复至 63.54%（双端均检出目标上的条件 F1 为 93.61%），加入外观后进一步提高到 63.91%（条件 F1 为 93.87%）。在 V2U4Real 实采数据上，仅使用车辆标注框的位置和类别，加入重度模拟偏移后，直接距离匹配降至 31.67%，本文方法仍保持 95.87% 的配对 F1（精确率 97.50%）。

针对连续帧配对问题，本文分别保存近期位置校准结果和车辆配对记录。当当前帧线索不足时，先检验旧校准结果能否继续使用；当旧配对与当前观测冲突时，动态降低旧记录影响，限制加入历史后当前帧原匹配得分的下降幅度，并仅用可靠配对更新记录。在 5,215 帧次强抖动与编号互换测试中，采用相同更新规则时，动态调整权重使超过预设上限的帧次从 51 降至 0，最大单步损失由 3.13 m 压至 0.98 m，F1 保持稳定（56.30% 对比固定权重 56.37%）。在 Griffin-25m 验证集重度模拟偏移下筛出的 110 次车辆复见事件中，无历史、仅配对记录、同时使用两类记录分别在复见首帧正确配对 79 次、80 次和 91 次；在测试集与高空 Griffin-40m 重度偏移下，连续帧方法分别达到 64.20% 与 84.74%（联合外观）的配对 F1。

本文还实现了空地目标配对本地回放原型系统。系统对预加载的 5,007 帧数据顺序回放，所得整体 F1 与离线结果差值小于 \(10^{-6}\)。该测试验证了本地配对流程的回放一致性，不含上游目标检测、外观特征提取与无线通信。

关键词：空地协同；跨视角目标配对；位置校准；视觉特征融合；代价约束历史

## Abstract

On urban roads, ground vehicles can observe nearby traffic, yet their line of sight is frequently blocked by large vehicles and buildings; unmanned aerial vehicles (UAVs) observe the same scene from above and complement the ground view. Combining observations from both sides first requires determining which detections correspond to the same vehicle. Taking independently detected vehicle positions and categories from the aerial and ground platforms as primary inputs—and optionally adding appearance cues when synchronized images are available—this thesis identifies co-observed vehicles at each timestamp without using cross-view identity annotations at inference, while allowing unmatched unilateral targets to remain unpaired. Two main challenges are addressed: (1) how to accurately pair vehicles in a single frame when the positions reported by the two sides suffer from a global offset; and (2) how to leverage historical records across consecutive frames when vehicles briefly disappear or local tracking IDs swap, without letting stale errors distort subsequent decisions.

For single-frame target pairing, this thesis proposes a method that combines geometric position calibration with optional visual appearance. Because horizontal inter-vehicle distances on the same side remain invariant under global planar translation and rotation, the method estimates the cross-view pose offset from same-side distance consistency and verifies whether the calibrated result is reliable. When synchronized images are available, pretrained vision models are further used to compare vehicle appearance and disambiguate candidates that are difficult to separate by position alone. Under severe simulated pose drift on the Griffin-25m test set, direct distance matching drops to 8.06% F1, whereas our geometry-only calibration restores F1 to 63.54% (93.61% conditional F1 on co-detected vehicles) and adding visual appearance further reaches 63.91% (93.87% conditional F1). On the real-world V2U4Real dataset using only labeled vehicle box positions and categories under severe simulated drift, direct distance matching falls to 31.67% while our method maintains 95.87% F1 (97.50% precision).

For consecutive-frame target pairing, this thesis maintains recent pose-calibration records and vehicle-pairing records separately. When current-frame cues are insufficient for fresh calibration, a recent calibration record is tested against current-frame evidence before reuse; when historical pairings conflict with current observations, the influence of history is dynamically scaled down to bound the one-step drop in the current-frame matching objective, and only reliable pairings are written back. Across 5,215 frames under severe jitter and ID-swap testing with the same update rule, dynamic weight scaling reduces over-budget frames from 51 to 0 and lowers the maximum one-step objective drop from 3.13 m to 0.98 m while keeping F1 steady (56.30% vs. 56.37% for fixed weights). Across 110 screened vehicle re-appearance events under severe simulated drift on the Griffin-25m validation set, first-frame correct pairings increase from 79 (no history) and 80 (pairing history only) to 91 (both histories). Under severe drift, the multi-frame method further raises F1 to 64.20% on the Griffin-25m test set, and reaches 84.74% on the Griffin-40m test set when combined with appearance cues.

Finally, a local replay prototype system for aerial-ground target pairing is implemented. Sequential replay over 5,007 preloaded frames matches offline evaluation within \(10^{-6}\) in aggregate F1. This test verifies replay consistency for the local pairing pipeline and does not include upstream object detection, appearance feature extraction, or wireless communication.

Key words：Aerial-Ground Cooperation; Cross-View Target Pairing; Pose Calibration; Visual Feature Fusion; Bounded Temporal History
