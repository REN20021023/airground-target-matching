#!/usr/bin/env python3
"""Build self-contained 16:9 HTML5 defense presentation (v20.0) aligned 100% with v20 thesis."""
from __future__ import annotations

import base64
from pathlib import Path

FIGS = Path('/root/rjy/thesis_v1/figures')
OUT_V20 = Path('/root/rjy/thesis_v1/答辩展示.html')


def b64_img(name: str) -> str:
    raw = (FIGS / name).read_bytes()
    mime = 'image/png' if name.endswith('.png') else 'image/svg+xml'
    return f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')


def main() -> None:
    slides = [
        '''
        <section class="slide cover">
          <div class="badge">西北工业大学 · 软件学院 · 硕士学位论文答辩汇报（v1.0）</div>
          <h1>基于空地协同的跨视角多目标一致性对齐方法研究</h1>
          <p class="sub">融合位置与外观信息的单帧目标配对（VFM-RC / RC-Only） · 历史信息与代价约束的连续帧目标配对（Budget-ST-RC+） · 回放原型系统</p>
          <div class="meta-grid">
            <div><span>汇报人</span><b>任姜毓</b></div>
            <div><span>指导教师</span><b>魏倩茹 副教授</b></div>
            <div><span>专业类别</span><b>电子信息（软件工程）</b></div>
            <div><span>评测协议</span><b>Griffin-25m（测试集 7 景 / 扩展测试集 32 景 / 验证集 10 景）· Griffin-40m（8 景）· V2U4Real（9 景）· AG-VPReID（实拍行人）</b></div>
          </div>
        </section>''',

        f'''
        <section class="slide">
          <h2>01 任务定义与研究边界：在哪发生、本文负责到哪</h2>
          <div class="fig-wrap"><img src="{b64_img('fig1_scene.png')}" alt="路口中的空地协同观测"/></div>
          <div class="takeaway">任务定义：给定同一时刻两端的目标框位置与类别（可选同步图像外观），判断哪些检测框来自同一物理目标，允许单侧目标留空。<br/>研究边界：同步/近同步、近水平道路、目标级输入，推理时不输入跨视角身份标注；输出空地目标配对，不替代检测或轨迹融合；不作无线码率实测。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>02 输入输出与总体研究路线</h2>
          <div class="fig-wrap"><img src="{b64_img('fig1_research_outline.png')}" alt="研究内容与章节安排"/></div>
          <div class="takeaway">紧扣两项核心问题（单帧偏移与局部歧义、连续帧漏检与串号扩散）及本地回放验证，开发集锁定参数后跨协议冻结评测。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>03 评测体系：以 Griffin 为核心主基准，两套真实数据补充外验</h2>
          <div class="stack-col">
            <div class="fig-wrap small"><img src="{b64_img('fig2_griffin_scene_sample.png')}" alt="Griffin 空地观测样例"/></div>
            <div class="fig-wrap small"><img src="{b64_img('fig2_v2u4real_camera_sample.png')}" alt="V2U4Real 实采空地观测"/></div>
          </div>
          <div class="takeaway">主基准：Griffin（25 m 主评测集含真实预测框+9 路图像+连续视频，40 m 高空子集测反向杂波迁移）；补充真实数据集：V2U4Real（9 景实采 LiDAR 标注框测纯几何/时序）与 AG-VPReID（4,377 张实拍行人裁剪测纯外观判别），口径独立、不混比。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>04 第 3 章方法（1/3）：基于空间关系的位置偏差估计</h2>
          <div class="fig-wrap"><img src="{b64_img('fig3-2a_pose_calibration_flow.png')}" alt="估计位置偏差"/></div>
          <div class="takeaway">利用同侧任意两车水平间距在平面刚体变换下不变的性质，并行生成多车团、稀疏两车对与局部初值三路候选，经 5 步 Cauchy 鲁棒迭代精化估计整体位姿偏移。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>05 第 3 章方法（2/3）：校准结果检验与车辆关系筛选</h2>
          <div class="fig-wrap"><img src="{b64_img('fig3-2b_safety_gate_disambiguation.png')}" alt="检验校准结果"/></div>
          <div class="takeaway">基于内点成对距离中位残差决定采纳校准或退回原坐标以保护无漂移帧；邻车关系筛选 RC-RE+ 在 5 档测试完成 1,043/1,043 帧（+0.36 ms/帧），聚合 F1 与 RC-Only 持平，定位为未证实独立增益的受控补充机制。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>06 第 3 章方法（3/3）：冻结视觉外观与双向归一化（可选分支）</h2>
          <div class="two-col">
            <div class="fig-wrap"><img src="{b64_img('fig3-3a_vfm_crop_extraction.png')}" alt="从目标框裁剪图像"/></div>
            <div class="fig-wrap"><img src="{b64_img('fig3-3b_dualsm_normalization.png')}" alt="外观相似度双向归一化"/></div>
          </div>
          <div class="takeaway">具备同步图像时，通过三维框投影裁剪并由冻结 OpenCLIP ViT-B/32（512 维）+ DINOv2 ViT-S/14（384 维）提取特征，经双向归一化消偏后有界接入候选排序、稀疏补配与终分配（VFM-RC）。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>07 第 3 章实验（1/3）：随漂移增大的趋势与精度—精确率权衡</h2>
          <div class="fig-wrap"><img src="{b64_img('fig3-7_real_aerial_comparison_grid.png')}" alt="Griffin-25m与Griffin-40m实景匹配对比"/></div>
          <div class="takeaway">Griffin-25m 留出 7 景上，距离分配在无漂移/轻度/重度/极端分别为 65.99% / 51.42% / 8.06% / 3.99%；重度漂移下 RANSAC-2Pt F1（65.26%）高于 RC-Only（63.54%），但 RC-Only 精确率更高（93.39% vs 92.84%）且保护无漂移帧（关门控重度 +1.63 pp、无漂移 −0.15 pp）。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>08 第 3 章实验（2/3）：V2U4Real 实采标注框精度与耗时权衡</h2>
          <div class="fig-wrap"><img src="{b64_img('fig3-8_accuracy_latency_tradeoff.png')}" alt="精度与耗时权衡"/></div>
          <div class="takeaway">在 V2U4Real 实采标注框、重度模拟漂移设置下，RC-Only 在等时对照中 F1 更高（6.50 ms/帧、95.87% vs 300 次采样 90.12±0.57%），并在多预算对照中以更短匹配时间（6.74 ms/帧）达到与 2,000 次采样（42.47 ms/帧、95.68±0.30%）相近的 F1。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>09 第 3 章实验（3/3）：同帧案例与外观工作点对比</h2>
          <div class="fig-wrap"><img src="{b64_img('fig3-7_real_aerial_comparison_grid.png')}" alt="空地实景多方法匹配对比"/></div>
          <div class="takeaway">Griffin-25m 官方验证重度漂移（12,616 参考对 / 1,833 双端均检出）：VFM-RC（双向归一默认点）将全量 F1 由 15.67% 提至 16.45%（精确率 43.32%）；直接余弦工作点 F1 18.32% 但精确率降至 41.16%，且在 40 m 无漂移帧误配由 65 增至 972。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>10 第 4 章方法（1/2）：连续帧历史信息维护流程</h2>
          <div class="fig-wrap"><img src="{b64_img('fig4-1_budget_st_architecture.png')}" alt="连续帧配对流程"/></div>
          <div class="takeaway">分开维护近期配对记录（1.0 s 生存期 + 强冲突暂停）与近期位置校准记录（2.0 s 单向写入、跳变覆盖、经当前帧独立校验复用且禁止回写）。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>11 第 4 章方法（2/2）：代价约束与共识记录更新</h2>
          <div class="stack-col">
            <div class="fig-wrap small"><img src="{b64_img('fig4-2a_fixed_weight_error_loop.png')}" alt="固定权重历史引发的错配累积"/></div>
            <div class="fig-wrap small"><img src="{b64_img('fig4-2b_budget_safe_update_flow.png')}" alt="历史限权与安全更新流程"/></div>
          </div>
          <div class="takeaway">在冻结候选集合上按外部冲突总量 A_t 闭式调权 w_t = min(λ_max, η / A_t)，严格约束同一候选集合上当帧原匹配得分单步下降 ≤ η，并仅回写双解共识边限制错误历史扩散。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>12 第 4 章实验（1/2）：代价上限消融与越线拦截片段</h2>
          <div class="fig-wrap"><img src="{b64_img('fig4-6_real_temporal_comparison_grid.png')}" alt="连续帧多方法实景匹配对比"/></div>
          <div class="takeaway">在 5,215 帧次强抖动与串号压测中，同共识更新下固定权重与动态限权超限帧次分别为 51 和 0，F1 为 56.37% 和 56.30%；截取片段（95–148 帧）内动态限权超限 0 帧，其中第 135 帧为 0.00 m（固定权重 2.55 m）。</div>
        </section>''',

        '''
        <section class="slide">
          <h2>13 第 4 章实验（2/2）：固定参考点复见对照与边界</h2>
          <table class="data-tbl">
            <thead>
              <tr><th>前端与工况（Griffin-25m 官方验证 10 景）</th><th>无历史</th><th>仅配对历史</th><th>两类历史</th><th>整体 F1（无 / 仅 / 两类）</th></tr>
            </thead>
            <tbody>
              <tr><td>视觉+几何 · 无漂移（入选 122 次）</td><td>120 / 122</td><td>120 / 122</td><td>120 / 122</td><td>21.58% / 21.59% / 21.14%</td></tr>
              <tr><td><b>视觉+几何 · 重度漂移（入选 110 次）</b></td><td>79 / 110</td><td>80 / 110</td><td><b>91 / 110</b></td><td>16.44% / 16.60% / <b>18.02%</b></td></tr>
              <tr><td>纯几何 · 重度漂移（入选 110 次）</td><td>78 / 110</td><td>78 / 110</td><td><b>89 / 110</b></td><td>16.19% / 16.42% / <b>17.72%</b></td></tr>
              <tr><td>视觉+几何 · 位姿突变（入选 117 次）</td><td>89 / 117</td><td>90 / 117</td><td><b>99 / 117</b></td><td>17.98% / 18.11% / <b>18.76%</b></td></tr>
            </tbody>
          </table>
          <div class="takeaway">口径透明：前两组共享 cost_rc，两类历史组复用校准改变 cost_pm 并按自身冻结图统计 0 超限；视觉+几何无漂移下两类历史配置整体 F1 由 21.58% 降至 21.14%（触发 75 帧校准复用）；与 2024 本地适配基线在 12 个工况上各胜 6 项。</div>
        </section>''',

        f'''
        <section class="slide">
          <h2>14 第 5 章系统：四层 B/S 架构与本地回放案例</h2>
          <div class="fig-wrap"><img src="{b64_img('fig5-2_real_playback_records.png')}" alt="本地回放案例"/></div>
          <div class="takeaway">原型封装纯几何校准核与连续帧时序模块（未加载视觉分支），在 26 景 5,007 帧预加载本地顺序 HTTP 回放中与离线差值 &lt; 10⁻⁶；正常帧找回全部 7/7 双端检出（20.71 ms），无共视边界帧安全拒判保留原坐标（5.37 ms）。</div>
        </section>''',

        '''
        <section class="slide">
          <h2>15 总结、现有限制与后续展望</h2>
          <div class="grid-3">
            <div class="card">
              <h3>单帧目标配对（第 3 章）</h3>
              <p><b>结果：</b>V2U4Real 重度漂移纯几何 95.87%（等时更高、多预算更省时）；官方验证集加仿真外观 15.67% → 16.45%。</p>
              <p><b>限制：</b>测试集安全门控以略低 F1 换高精确率；默认双归一精确率更高但 F1 较低；RE+ 未证实独立增益。</p>
            </div>
            <div class="card">
              <h3>连续帧目标配对（第 4 章）</h3>
              <p><b>结果：</b>同共识更新下超限由 51/5,215 降至 0/5,215；视觉+几何重度漂移入选复见首帧由 79/110 提至 91/110。</p>
              <p><b>限制：</b>代价上限针对冻结候选图原得分；缺“仅校准历史”独立臂；无漂移视觉两类历史降 0.44 pp；与 2024 适配 6:6。</p>
            </div>
            <div class="card">
              <h3>原型与展望（第 5–6 章）</h3>
              <p><b>结果：</b>5,007 帧预加载本地顺序回放与离线一致（&lt;10⁻⁶），全部受控行为测试通过。</p>
              <p><b>展望：</b>独立事件四臂归因与对称车列实证；真实多模态图像/检测整链验证；6-DoF 与嵌入式实机测评。</p>
            </div>
          </div>
          <div class="thanks">敬请各位评审专家批评指正！</div>
        </section>''',
    ]

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>任姜毓 硕士学位论文答辩展示 v1.0</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "PingFang SC", "Microsoft YaHei", "SimHei", sans-serif; background: #0f172a; color: #1e293b; overflow: hidden; }}
  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
  .slide {{ display: none; width: 1280px; height: 720px; background: #ffffff; border-radius: 12px; padding: 34px 44px 28px; box-shadow: 0 24px 60px rgba(0,0,0,0.45); flex-direction: column; justify-content: space-between; }}
  .slide.active {{ display: flex; }}
  .cover {{ background: linear-gradient(135deg, #172a4a 0%, #0f172a 100%); color: #fff; justify-content: center; gap: 22px; }}
  .cover .badge {{ display: inline-block; align-self: flex-start; padding: 6px 14px; border-radius: 999px; background: rgba(56,189,248,0.18); color: #7dd3fc; font-size: 16px; font-weight: 700; }}
  .cover h1 {{ font-size: 40px; line-height: 1.25; }}
  .cover .sub {{ font-size: 19px; color: #cbd5e1; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-top: 22px; }}
  .meta-grid > div {{ background: rgba(255,255,255,0.08); padding: 12px 16px; border-radius: 8px; display: flex; flex-direction: column; gap: 4px; }}
  .meta-grid span {{ font-size: 13px; color: #94a3b8; }}
  .meta-grid b {{ font-size: 16px; color: #f8fafc; }}
  h2 {{ font-size: 26px; color: #172a4a; border-left: 5px solid #0f766e; padding-left: 14px; }}
  .fig-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; margin: 10px 0; }}
  .fig-wrap img {{ max-width: 100%; max-height: 495px; object-fit: contain; }}
  .fig-wrap.small img {{ max-height: 220px; }}
  .two-col {{ flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: center; }}
  .stack-col {{ flex: 1; display: flex; flex-direction: column; gap: 10px; justify-content: center; }}
  .takeaway {{ background: #f0fdfa; border-left: 4px solid #0f766e; padding: 12px 16px; border-radius: 6px; font-size: 15.5px; line-height: 1.5; color: #1e293b; }}
  .data-tbl {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 16px; }}
  .data-tbl th, .data-tbl td {{ padding: 11px 12px; text-align: center; border-bottom: 1px solid #cbd5e1; }}
  .data-tbl th {{ border-top: 2px solid #0f172a; border-bottom: 1.5px solid #0f172a; background: #f8fafc; color: #172a4a; }}
  .data-tbl tbody tr:last-child td {{ border-bottom: 2px solid #0f172a; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; flex: 1; align-items: stretch; margin: 16px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-top: 4px solid #0f766e; border-radius: 8px; padding: 18px; display: flex; flex-direction: column; gap: 12px; }}
  .card h3 {{ font-size: 19px; color: #172a4a; }}
  .card p {{ font-size: 15px; line-height: 1.6; }}
  .thanks {{ text-align: center; font-size: 22px; font-weight: 700; color: #0f766e; padding-top: 6px; }}
  .nav {{ position: fixed; bottom: 14px; right: 24px; color: #94a3b8; font-size: 14px; }}
</style>
</head>
<body>
<div class="deck">
  {''.join(slides)}
</div>
<div class="nav"><span id="pg">1</span> / {len(slides)} （← / → 翻页）</div>
<script>
  const ss = document.querySelectorAll('.slide');
  let cur = 0;
  function show(i) {{
    cur = Math.max(0, Math.min(ss.length - 1, i));
    ss.forEach((s, idx) => s.classList.toggle('active', idx === cur));
    document.getElementById('pg').textContent = cur + 1;
  }}
  show(0);
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ') show(cur + 1);
    if (e.key === 'ArrowLeft') show(cur - 1);
  }});
</script>
</body>
</html>'''
    OUT_V20.write_text(html, encoding='utf-8')
    print(f'SLIDES SAVED: {OUT_V20} ({OUT_V20.stat().st_size:,} B, {len(slides)} slides)')


if __name__ == '__main__':
    main()
