#!/usr/bin/env python3
"""Cleanly regenerate Chapter 3 & Chapter 4 method figures in /root/rjy/thesis_v1/figures/
strictly per /root/rjy/第3章与第4章_修改工单.md Section 4:
  - fig3-1: Clean end-to-end single-frame pipeline; optional image branch feeds BOTH calibration ranking & final pairing; optional neighbor filter strictly on geometry-only path; NO SigLIP/768-dim, NO formulas/thresholds.
  - fig3-2a: Clean pose offset estimation (no specific perturbation numbers like 5-8 m / 20-32 deg).
  - fig3-2b: Clean calibration check (conceptual criteria, no specific threshold numbers).
  - fig3-3a (图 3-4): ONLY default frozen encoders OpenCLIP ViT-B/32 (512-dim) & DINOv2 ViT-S/14 (384-dim) — ZERO SigLIP / 768-dim!
  - fig3-3b (图 3-5): Compact 4x4 schematic matrix clearly labeled as schematic example (no experimental AUROC claim banner).
  - fig4-1: Clean sequential pipeline strictly in execution order; two short side-lines for pose memory & pair memory at distinct stages; ZERO formulas, ZERO thresholds, ZERO mini loss curve, ZERO 'VFM-RC-RE+'.
  - fig4-2a: Strictly explains how ID swap causes erroneous records to persist (no '1,630' experiment number or overstatement).
  - fig4-2b: Strictly explains weight computation -> pairing -> consensus filtering (no thresholds/formulas).
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT = Path('/root/rjy/thesis_v1/figures')
CROPS_DIR = Path('/tmp/ch2_real_crops')

FONT_BOLD = '/tmp/thesis_fonts/ThesisSansSC-Bold.otf'
FONT_REG = '/tmp/thesis_fonts/ThesisSansSC-Regular.otf'

WHITE = (255, 255, 255)
INK = (30, 41, 59)
NAVY = (23, 42, 74)
SLATE = (100, 116, 139)
BORDER = (203, 213, 225)
CARD_BG = (248, 250, 252)
BLUE = (37, 99, 235)
BLUE_BG = (239, 246, 255)
ORANGE = (217, 119, 6)
ORANGE_BG = (255, 251, 235)
TEAL = (15, 118, 110)
TEAL_BG = (240, 253, 250)
RED = (185, 28, 28)
RED_BG = (254, 242, 242)
GRAY_BG = (241, 245, 249)


def font(bold: bool, sz: int):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, sz)


def text_center(dr: ImageDraw.ImageDraw, cx: float, cy: float, s: str, f, fill):
    bb = dr.textbbox((0, 0), s, font=f)
    dr.text((cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2), s, font=f, fill=fill)


def draw_arrow(dr: ImageDraw.ImageDraw, p1, p2, fill, width=5, head=14):
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    px, py = -uy, ux
    bx, by = x2 - ux * head, y2 - uy * head
    dr.line([(x1, y1), (bx, by)], fill=fill, width=width)
    dr.polygon([(x2, y2), (bx + px * head * 0.55, by + py * head * 0.55), (bx - px * head * 0.55, by - py * head * 0.55)], fill=fill)


def draw_dashed_arrow(dr: ImageDraw.ImageDraw, p1, p2, fill, width=4, head=13, dash=12, gap=8):
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    px, py = -uy, ux
    pos = 0.0
    end_line = max(0.0, dist - head)
    while pos < end_line:
        e = min(end_line, pos + dash)
        dr.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * e, y1 + uy * e)], fill=fill, width=width)
        pos += dash + gap
    bx, by = x2 - ux * head, y2 - uy * head
    dr.polygon([(x2, y2), (bx + px * head * 0.55, by + py * head * 0.55), (bx - px * head * 0.55, by - py * head * 0.55)], fill=fill)


def make_fig3_1() -> None:
    """图 3-1 单帧配对流程: clean readable main path + optional visual branch feeding calibration & pairing + geometry-only neighbor filter."""
    W, H = 1800, 740
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Left Input Column
    dr.rounded_rectangle([24, 30, 380, 710], radius=18, fill=CARD_BG, outline=NAVY, width=3)
    dr.rounded_rectangle([24, 30, 380, 82], radius=18, fill=NAVY)
    dr.rectangle([24, 66, 380, 82], fill=NAVY)
    text_center(dr, 202, 56, '当帧空地观测输入', font(True, 22), WHITE)

    a_im = ImageOps.fit(Image.open(CROPS_DIR / 'a_016093.png').convert('RGB'), (310, 175))
    g_im = ImageOps.fit(Image.open(CROPS_DIR / 'gf_016093.png').convert('RGB'), (310, 175))
    im.paste(a_im, (47, 102))
    dr.rectangle([45, 100, 359, 279], outline=ORANGE, width=2)
    text_center(dr, 202, 298, '空端目标框（位置、类别）', font(True, 19), ORANGE)

    im.paste(g_im, (47, 332))
    dr.rectangle([45, 330, 359, 509], outline=BLUE, width=2)
    text_center(dr, 202, 528, '地端目标框（位置、类别）', font(True, 19), BLUE)

    dr.rounded_rectangle([46, 564, 358, 686], radius=12, fill=TEAL_BG, outline=TEAL, width=2)
    text_center(dr, 202, 598, '可选：同步多视角图像', font(True, 19), TEAL)
    text_center(dr, 202, 634, '有图像时启用外观辅助支线', font(False, 17), INK)
    text_center(dr, 202, 662, '无图像时直接运行纯几何支路', font(False, 17), SLATE)

    # Main top pipeline: Spatial alignment & check -> One-to-one matching
    dr.rounded_rectangle([430, 30, 1340, 396], radius=18, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 885, 62, '空间关系主干：位置对齐、结果检验与一对一匹配', font(True, 23), BLUE)

    # Box 1: Spatial Alignment & Check (3.3)
    dr.rounded_rectangle([458, 96, 868, 368], radius=14, fill=WHITE, outline=BLUE, width=2)
    dr.rounded_rectangle([458, 96, 868, 144], radius=14, fill=(219, 234, 254))
    dr.rectangle([458, 130, 868, 144], fill=(219, 234, 254))
    text_center(dr, 663, 120, '基于空间关系的位置对齐（第 3.3 节）', font(True, 19), BLUE)
    dr.text((482, 166), '1. 比较同侧目标间距，提出暂定对应', font=font(False, 18), fill=INK)
    dr.text((482, 202), '2. 估计坐标平移与旋转并加权精化', font=font(False, 18), fill=INK)
    dr.text((482, 238), '3. 检验对齐可靠性，避免盲目拉偏', font=font(False, 18), fill=INK)
    dr.rounded_rectangle([482, 286, 844, 344], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    text_center(dr, 663, 315, '有足够支持 → 采纳对齐｜不足 → 保留原坐标', font(True, 16), NAVY)

    draw_arrow(dr, (872, 232), (918, 232), fill=BLUE, width=5, head=14)

    # Box 2: One-to-one matching (3.4)
    dr.rounded_rectangle([922, 96, 1312, 250], radius=14, fill=WHITE, outline=TEAL, width=2)
    dr.rounded_rectangle([922, 96, 1312, 144], radius=14, fill=(204, 251, 241))
    dr.rectangle([922, 130, 1312, 144], fill=(204, 251, 241))
    text_center(dr, 1117, 120, '一对一目标匹配（第 3.4 节）', font(True, 20), TEAL)
    dr.text((944, 164), '· 在确定后的坐标上建立一一对应', font=font(False, 18), fill=INK)
    dr.text((944, 200), '· 允许无对应目标留空不强行配对', font=font(False, 18), fill=INK)

    # Optional geometry-only neighbor filter box cleanly separated below Box 2
    dr.rounded_rectangle([922, 272, 1312, 368], radius=12, fill=GRAY_BG, outline=SLATE, width=2)
    text_center(dr, 1117, 302, '可选：邻近关系补充筛选', font(True, 18), SLATE)
    text_center(dr, 1117, 338, '仅作纯空间支路可选步骤，不与外观叠加', font(False, 16), SLATE)
    draw_dashed_arrow(dr, (1117, 252), (1117, 270), fill=SLATE, width=3, head=9)

    # Bottom Optional Appearance Branch (3.5) feeding BOTH Candidate Ranking & Rescue/Final Matching
    dr.rounded_rectangle([430, 446, 1340, 710], radius=18, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 885, 478, '可选支路：外观辅助匹配（第 3.5 节，仅具备同步图像时启用）', font(True, 22), TEAL)

    # 3 compact sub-steps inside appearance branch
    steps = [
        (456, 712, '1. 目标图像裁剪', '将三维框投影至相机画面\n裁出车辆局部图像'),
        (742, 1020, '2. 冻结编码器提特征', 'OpenCLIP ViT-B/32（512 维）\nDINOv2 ViT-S/14（384 维）'),
        (1050, 1314, '3. 双向比较得亲和度', '从空端与地端双向比对\n抑制单侧普通车辆虚高'),
    ]
    for sx1, sx2, st, sb in steps:
        dr.rounded_rectangle([sx1, 514, sx2, 684], radius=12, fill=WHITE, outline=TEAL, width=2)
        text_center(dr, (sx1 + sx2) / 2, 548, st, font(True, 19), TEAL)
        lines = sb.split('\n')
        for li, ln in enumerate(lines):
            text_center(dr, (sx1 + sx2) / 2, 602 + li * 36, ln, font(False, 17), INK)
    draw_arrow(dr, (714, 599), (740, 599), fill=TEAL, width=4, head=11)
    draw_arrow(dr, (1022, 599), (1048, 599), fill=TEAL, width=4, head=11)

    # Arrows from input -> main & optional branch
    draw_arrow(dr, (382, 232), (426, 232), fill=NAVY, width=5, head=14)
    draw_dashed_arrow(dr, (382, 622), (426, 622), fill=TEAL, width=4, head=13)

    # Arrows from Appearance Branch UP to BOTH Calibration (candidate ranking) AND Pairing (rescue/fusion)
    draw_dashed_arrow(dr, (663, 444), (663, 398), fill=TEAL, width=4, head=13)
    dr.rounded_rectangle([540, 405, 786, 437], radius=8, fill=WHITE, outline=TEAL, width=2)
    text_center(dr, 663, 421, '辅助候选位姿排序', font(True, 16), TEAL)

    draw_dashed_arrow(dr, (1180, 444), (1180, 398), fill=TEAL, width=4, head=13)
    dr.rounded_rectangle([1018, 405, 1332, 437], radius=8, fill=WHITE, outline=TEAL, width=2)
    text_center(dr, 1175, 421, '辅助未校准补配与终配对融合', font(True, 16), TEAL)

    # Right Output Column
    dr.rounded_rectangle([1390, 30, 1776, 710], radius=18, fill=CARD_BG, outline=TEAL, width=3)
    dr.rounded_rectangle([1390, 30, 1776, 82], radius=18, fill=TEAL)
    dr.rectangle([1390, 66, 1776, 82], fill=TEAL)
    text_center(dr, 1583, 56, '当帧空地配对输出', font(True, 22), WHITE)

    # Before box
    dr.rounded_rectangle([1418, 110, 1748, 344], radius=14, fill=RED_BG, outline=RED, width=2)
    text_center(dr, 1583, 138, '校准前：存在偏移与单侧杂波', font(True, 18), RED)
    for px, py in [(1460, 200), (1530, 250), (1600, 195), (1660, 270)]:
        dr.rectangle([px - 9, py - 9, px + 9, py + 9], fill=BLUE)
    for px, py in [(1505, 180), (1578, 226), (1648, 176), (1710, 240), (1490, 302), (1705, 308)]:
        dr.ellipse([px - 9, py - 9, px + 9, py + 9], fill=ORANGE)
    text_center(dr, 1583, 324, '蓝方：地端目标   橙圆：空端目标', font(False, 16), SLATE)

    draw_arrow(dr, (1583, 350), (1583, 396), fill=TEAL, width=5, head=14)

    # After box
    dr.rounded_rectangle([1418, 404, 1748, 682], radius=14, fill=TEAL_BG, outline=TEAL, width=2)
    text_center(dr, 1583, 434, '配对后：一对一对应 + 单侧留空', font(True, 18), TEAL)
    for px, py in [(1472, 504), (1548, 562), (1618, 498), (1665, 588)]:
        dr.ellipse([px - 20, py - 20, px + 20, py + 20], outline=TEAL, width=3)
        dr.rectangle([px - 8, py - 8, px + 8, py + 8], fill=BLUE)
        dr.ellipse([px - 5, py - 5, px + 11, py + 11], fill=ORANGE)
    for px, py in [(1485, 622), (1712, 514)]:
        dr.ellipse([px - 8, py - 8, px + 8, py + 8], fill=SLATE)
        dr.line([(px - 11, py - 11), (px + 11, py + 11)], fill=RED, width=3)
        dr.line([(px - 11, py + 11), (px + 11, py - 11)], fill=RED, width=3)
    text_center(dr, 1583, 656, '绿圈：已配对车辆   红叉：单侧留空', font(True, 16), TEAL)

    draw_arrow(dr, (1344, 210), (1386, 210), fill=TEAL, width=6, head=16)
    im.save(OUT / 'fig3-1_vfm_rc_re_architecture.png', dpi=(300, 300))


def make_fig3_2a() -> None:
    """图 3-2 估计位置偏差: clean multi-branch estimation without specific perturbation ranges."""
    W, H = 1600, 560
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle([32, 34, 410, 404], radius=16, fill=CARD_BG, outline=BORDER, width=3)
    text_center(dr, 221, 70, '输入：当帧空地目标中心', font(True, 22), NAVY)
    for px, py in [(115, 165), (245, 195), (175, 295), (105, 340)]:
        dr.rectangle([px - 10, py - 10, px + 10, py + 10], fill=BLUE)
    for px, py in [(205, 138), (332, 168), (265, 255), (218, 330), (345, 298)]:
        dr.ellipse([px - 10, py - 10, px + 10, py + 10], fill=ORANGE)
    text_center(dr, 221, 376, '蓝：地端目标   橙：含偏移空端目标', font(False, 17), SLATE)

    branches = [
        (468, 34, '分支 A：多车一致群组', '按同侧车距相容性寻找互不冲突群组', '适用于共视多辆车时的全局偏移估计', BLUE, BLUE_BG),
        (468, 162, '分支 B：稀疏两车对', '筛选间距高度接近的两车组合生成候选', '用于仅共视两辆车时的稀疏帧补全', TEAL, TEAL_BG),
        (468, 290, '分支 C：局部鲁棒初值', '从原始位置起步执行局部加权迭代', '适用于偏移较小时的低方差稳定求解', ORANGE, ORANGE_BG),
    ]
    for bx, by, bt, b1, b2, acc, bg in branches:
        dr.rounded_rectangle([bx, by, bx + 480, by + 112], radius=14, fill=bg, outline=acc, width=3)
        dr.text((bx + 24, by + 14), bt, font=font(True, 21), fill=acc)
        dr.text((bx + 24, by + 48), b1, font=font(False, 18), fill=INK)
        dr.text((bx + 24, by + 78), b2, font=font(False, 17), fill=SLATE)
        draw_arrow(dr, (412, 218), (bx - 4, by + 56), fill=NAVY, width=3, head=11)
        dr.line([(bx + 482, by + 56), (990, by + 56)], fill=NAVY, width=3)
    dr.line([(990, 90), (990, 346)], fill=NAVY, width=3)
    draw_arrow(dr, (990, 218), (1044, 218), fill=NAVY, width=4, head=13)

    dr.rounded_rectangle([1048, 56, 1568, 382], radius=16, fill=WHITE, outline=NAVY, width=3)
    dr.rounded_rectangle([1048, 56, 1568, 114], radius=16, fill=NAVY)
    dr.rectangle([1048, 96, 1568, 114], fill=NAVY)
    text_center(dr, 1308, 85, '鲁棒迭代精化与候选择优', font(True, 22), WHITE)
    dr.text((1080, 140), '1. 滤除超出合理运动范围的异常候选', font=font(False, 19), fill=INK)
    dr.text((1080, 182), '2. 交替执行可留空配对与鲁棒加权求解', font=font(False, 19), fill=INK)
    dr.text((1080, 224), '3. 按支持配对数与总得分选出最优候选', font=font(False, 19), fill=INK)
    dr.rounded_rectangle([1080, 290, 1536, 352], radius=12, fill=BLUE_BG, outline=BLUE, width=2)
    text_center(dr, 1308, 321, '输出：最优候选位置变换（交下一步检验）', font(True, 20), BLUE)

    dr.rounded_rectangle([32, 434, 1568, 528], radius=14, fill=CARD_BG, outline=BORDER, width=2)
    dr.text((62, 452), '核心思路：', font=font(True, 20), fill=NAVY)
    dr.text((168, 452), '无论空端发生多大整体平移与水平转动，同一侧任意两辆车之间的水平间距在理想情况下保持不变；', font=font(False, 19), fill=INK)
    dr.text((168, 488), '只使用水平中心间距可屏蔽高空高度方向误差，通过三路互补初值兼顾多车场景、稀疏两车场景与小偏移场景。', font=font(False, 19), fill=INK)

    im.save(OUT / 'fig3-2a_pose_calibration_flow.png', dpi=(300, 300))


def make_fig3_2b() -> None:
    """图 3-3 检验校准结果: conceptual decision criteria without specific threshold numbers."""
    W, H = 1600, 480
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle([32, 130, 304, 330], radius=16, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 168, 194, '输入：', font(True, 22), BLUE)
    text_center(dr, 168, 232, '原坐标观测', font(True, 21), INK)
    text_center(dr, 168, 268, '与候选校正变换', font(True, 21), INK)

    draw_arrow(dr, (308, 230), (366, 230), fill=NAVY, width=5, head=14)

    dr.rounded_rectangle([372, 36, 1020, 444], radius=18, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 696, 74, '分层校准结果检验（比较原坐标与校正坐标）', font(True, 23), TEAL)

    dr.rounded_rectangle([404, 112, 988, 256], radius=14, fill=WHITE, outline=TEAL, width=2)
    text_center(dr, 696, 146, '多目标支撑情形（支持配对车数较多）', font(True, 21), TEAL)
    text_center(dr, 696, 186, '检查内点车距一致性，确认校正后支持配对数增加', font(False, 19), INK)
    text_center(dr, 696, 220, '或配对总得分与剩余位置误差均有明确改善', font(False, 19), INK)

    dr.rounded_rectangle([404, 278, 988, 414], radius=14, fill=WHITE, outline=BLUE, width=2)
    text_center(dr, 696, 312, '稀疏两目标情形（仅余两辆车支撑）', font(True, 21), BLUE)
    text_center(dr, 696, 352, '几何约束较弱，收紧车距一致性与剩余残差要求', font(False, 19), INK)
    text_center(dr, 696, 386, '避免在原本对准的帧上误校拟合检测噪声', font(False, 19), SLATE)

    draw_arrow(dr, (1024, 178), (1168, 178), fill=TEAL, width=5, head=14)
    text_center(dr, 1096, 150, '证据足够', font(True, 19), TEAL)

    draw_dashed_arrow(dr, (1024, 340), (1168, 340), fill=RED, width=5, head=14)
    text_center(dr, 1096, 312, '证据不足', font(True, 19), RED)

    dr.rounded_rectangle([1174, 104, 1568, 248], radius=16, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 1371, 154, '采纳校正坐标', font(True, 23), TEAL)
    text_center(dr, 1371, 198, '输出对齐后坐标用于最终配对', font(False, 19), INK)

    dr.rounded_rectangle([1174, 272, 1568, 414], radius=16, fill=CARD_BG, outline=SLATE, width=3)
    text_center(dr, 1371, 322, '保留原始坐标', font(True, 23), NAVY)
    text_center(dr, 1371, 366, '标记未触发校准，防止盲目拉偏', font(False, 19), SLATE)

    im.save(OUT / 'fig3-2b_safety_gate_disambiguation.png', dpi=(300, 300))


def make_fig3_3a() -> None:
    """图 3-4 车辆图像与外观特征: STRICTLY default encoders OpenCLIP ViT-B/32 (512-dim) & DINOv2 ViT-S/14 (384-dim) — ZERO SigLIP / 768-dim!"""
    # Keep left real crop column from existing fig3-3a if crisp, or redraw entire clean card!
    orig = Image.open(OUT / 'fig3-3a_vfm_crop_extraction.png').convert('RGB')
    w, h = orig.size
    # Cleanly redraw the center encoder box right on top of the exact canvas so the verified real crops on the left stay 100% crisp!
    dr = ImageDraw.Draw(orig)
    # Inspect proportions: original is ~1500x700; let's normalize by ratio so coordinates are exact regardless of pixel size
    # Wait: let's build a fresh crisp 1560x660 figure using the exact left crop card from orig!
    left_card = orig.crop((0, 0, int(w * 0.348), h))
    W, H = 1560, 640
    im = Image.new('RGB', (W, H), WHITE)
    left_fit = ImageOps.contain(left_card, (520, 600))
    im.paste(left_fit, (44, (H - left_fit.height) // 2))
    dr = ImageDraw.Draw(im)

    draw_arrow(dr, (545, 320), (626, 320), fill=NAVY, width=5, head=14)

    # Center card: Default frozen encoders ONLY (NO SigLIP, NO 768-dim!)
    dr.rounded_rectangle([634, 48, 1146, 592], radius=18, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 890, 92, '默认冻结预训练视觉编码器', font(True, 24), NAVY)
    text_center(dr, 890, 128, '参数保持不变 · 不重新训练主干网络', font(False, 18), SLATE)

    dr.rounded_rectangle([668, 162, 1112, 336], radius=14, fill=WHITE, outline=ORANGE, width=3)
    text_center(dr, 890, 202, 'OpenCLIP ViT-B/32', font(True, 24), ORANGE)
    text_center(dr, 890, 248, '输出 512 维全局语义特征向量', font(True, 19), INK)
    text_center(dr, 890, 290, '偏重车身颜色与整车外观语义', font(False, 18), SLATE)

    dr.rounded_rectangle([668, 364, 1112, 538], radius=14, fill=WHITE, outline=BLUE, width=3)
    text_center(dr, 890, 404, 'DINOv2 ViT-S/14', font(True, 24), BLUE)
    text_center(dr, 890, 450, '输出 384 维自监督结构特征向量', font(True, 19), INK)
    text_center(dr, 890, 492, '偏重车窗轮廓与局部部件纹理', font(False, 18), SLATE)

    draw_arrow(dr, (1154, 320), (1206, 320), fill=NAVY, width=5, head=14)

    # Right card: Feature normalization & raw similarity
    dr.rounded_rectangle([1214, 152, 1534, 488], radius=18, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 1374, 206, '外观特征融合', font(True, 23), TEAL)
    text_center(dr, 1374, 260, '两路向量分别归一化', font(False, 19), INK)
    text_center(dr, 1374, 300, '等权组合余弦相似度', font(False, 19), INK)
    dr.rounded_rectangle([1244, 344, 1504, 444], radius=12, fill=WHITE, outline=TEAL, width=2)
    text_center(dr, 1374, 378, '输出跨视角原始', font(True, 19), TEAL)
    text_center(dr, 1374, 412, '外观相似度矩阵', font(True, 19), TEAL)

    im.save(OUT / 'fig3-3a_vfm_crop_extraction.png', dpi=(300, 300))


def make_fig3_3b() -> None:
    """图 3-5 外观相似度双向归一化: compact 4x4 schematic matrix clearly labeled as schematic (no experimental numbers)."""
    W, H = 1560, 560
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Left panel: Raw cosine similarity (hubness schematic)
    dr.rounded_rectangle([36, 30, 660, 462], radius=18, fill=WHITE, outline=RED, width=3)
    text_center(dr, 348, 66, '单向原始相似度（易出现普通车霸榜）', font(True, 22), RED)

    raw_vals = [
        [0.64, 0.58, 0.76, 0.60],
        [0.59, 0.63, 0.78, 0.61],
        [0.55, 0.57, 0.81, 0.58],
        [0.58, 0.60, 0.75, 0.62],
    ]
    dual_vals = [
        [0.86, 0.06, 0.05, 0.03],
        [0.06, 0.84, 0.06, 0.04],
        [0.04, 0.06, 0.88, 0.02],
        [0.04, 0.05, 0.05, 0.14],
    ]

    def draw_mat(x0, y0, vals, is_dual):
        cw, ch = 104, 68
        for c in range(4):
            text_center(dr, x0 + c * cw + cw / 2, y0 - 20, f'空端{c + 1}', font(True, 18), ORANGE)
        for r in range(4):
            text_center(dr, x0 - 44, y0 + r * ch + ch / 2, f'地端{r + 1}', font(True, 18), BLUE)
            for c in range(4):
                v = vals[r][c]
                if not is_dual:
                    bg = (249, 115, 86) if c == 2 else (253, 186, 166)
                    fg = WHITE if c == 2 else INK
                else:
                    bg = TEAL if (r == c and v > 0.5) else (228, 245, 241)
                    fg = WHITE if (r == c and v > 0.5) else INK
                rx, ry = x0 + c * cw + 3, y0 + r * ch + 3
                dr.rectangle([rx, ry, rx + cw - 6, ry + ch - 6], fill=bg)
                text_center(dr, rx + (cw - 6) / 2, ry + (ch - 6) / 2, f'{v:.2f}', font(True if fg == WHITE else False, 19), fg)

    draw_mat(176, 126, raw_vals, False)
    text_center(dr, 348, 430, '空端3对所有地端候选分均偏高，易引发多车误配', font(False, 18), RED)

    # Center arrow
    draw_arrow(dr, (680, 246), (880, 246), fill=TEAL, width=6, head=16)
    text_center(dr, 780, 214, '双向归一化', font(True, 22), TEAL)
    text_center(dr, 780, 278, '两边各自比较', font(False, 18), SLATE)

    # Right panel: Bidirectional normalization schematic
    dr.rounded_rectangle([900, 30, 1524, 462], radius=18, fill=WHITE, outline=TEAL, width=3)
    text_center(dr, 1212, 66, '双向归一化后（保留两边都支持的对应）', font(True, 22), TEAL)
    draw_mat(1040, 126, dual_vals, True)
    text_center(dr, 1212, 430, '互为高分近邻的同车对更突出，单侧干扰车得分被压低', font(False, 18), TEAL)

    # Clean schematic disclaimer bar (NO experimental numbers!)
    dr.rounded_rectangle([36, 486, 1524, 538], radius=12, fill=CARD_BG, outline=BORDER, width=2)
    text_center(dr, 780, 512, '说明：图中矩阵数值为原理示意（非实测数据），用于展示同时从地端行方向与空端列方向比较后的抑偏效果。', font(False, 18), SLATE)

    im.save(OUT / 'fig3-3b_dualsm_normalization.png', dpi=(300, 300))


def make_fig4_1() -> None:
    """图 4-1 连续帧配对流程: strict execution order, two short side-lines for two memories, ZERO formulas/thresholds/loss curve!"""
    W, H = 1800, 680
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Top title banner
    dr.rounded_rectangle([24, 22, 1776, 74], radius=12, fill=NAVY)
    text_center(dr, 900, 48, '连续帧空地目标配对总体执行顺序（两类历史记录分别在不同阶段介入）', font(True, 22), WHITE)

    # ---- TOP SIDE-LINE: Pose calibration memory (enters BEFORE candidate graph freeze) ----
    dr.rounded_rectangle([545, 96, 1185, 206], radius=14, fill=ORANGE_BG, outline=ORANGE, width=3)
    text_center(dr, 865, 126, '支线一：位置校准记录（第 4.3.2 节）', font(True, 20), ORANGE)
    text_center(dr, 865, 162, '单帧校准缺乏支持时试复用近期校准，须经当前帧独立检验', font(False, 18), INK)
    text_center(dr, 865, 190, '仅高置信单帧校准可刷新记录，复用结果不反向写回', font(False, 16), SLATE)

    # ---- MAIN HORIZONTAL FLOW (y: 256..476) ----
    y_top, y_bot = 256, 466
    ym = (y_top + y_bot) // 2

    # Stage 1: Input & Single-view tracking
    dr.rounded_rectangle([24, y_top, 314, y_bot], radius=14, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 169, y_top + 38, '1. 帧输入与本端跟踪', font(True, 20), BLUE)
    a_im = ImageOps.fit(Image.open(CROPS_DIR / 'a_016093.png').convert('RGB'), (118, 86))
    g_im = ImageOps.fit(Image.open(CROPS_DIR / 'gf_016093.png').convert('RGB'), (118, 86))
    im.paste(a_im, (42, y_top + 66))
    im.paste(g_im, (176, y_top + 66))
    text_center(dr, 169, y_bot - 28, '空/地各自更新本端编号', font(False, 17), INK)

    draw_arrow(dr, (318, ym), (358, ym), fill=NAVY, width=5, head=13)

    # Stage 2: Ch3 single-frame frontend
    dr.rounded_rectangle([362, y_top, 646, y_bot], radius=14, fill=CARD_BG, outline=NAVY, width=3)
    text_center(dr, 504, y_top + 42, '2. 第 3 章单帧前端', font(True, 20), NAVY)
    text_center(dr, 504, y_top + 96, '执行单帧位置校准与检验', font(False, 18), INK)
    text_center(dr, 504, y_top + 132, '（具备图像时含外观特征）', font(False, 17), SLATE)

    draw_arrow(dr, (650, ym), (690, ym), fill=NAVY, width=5, head=13)

    # Stage 3: Determine & freeze candidate set and original scores
    dr.rounded_rectangle([694, y_top, 1024, y_bot], radius=14, fill=WHITE, outline=ORANGE, width=3)
    text_center(dr, 859, y_top + 42, '3. 确定当帧候选与原得分', font(True, 20), ORANGE)
    text_center(dr, 859, y_top + 96, '完成当帧有效坐标确定后', font(False, 18), INK)
    text_center(dr, 859, y_top + 132, '冻结候选集合与原匹配得分', font(True, 18), INK)

    # Connect Pose Memory down into Stage 3
    draw_dashed_arrow(dr, (860, 208), (860, y_top - 4), fill=ORANGE, width=4, head=12)

    draw_arrow(dr, (1028, ym), (1068, ym), fill=NAVY, width=5, head=13)

    # Stage 4: Bounded comparison on frozen candidates
    dr.rounded_rectangle([1072, y_top, 1446, y_bot], radius=14, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 1259, y_top + 42, '4. 同候选对比与限权求解', font(True, 20), TEAL)
    text_center(dr, 1259, y_top + 92, '先求无配对历史的当帧基准解', font(False, 18), INK)
    text_center(dr, 1259, y_top + 128, '冲突越大则自动压低旧记录权重', font(False, 18), INK)
    text_center(dr, 1259, y_top + 164, '限制原匹配得分单步下降幅度', font(True, 17), TEAL)

    draw_arrow(dr, (1450, ym), (1490, ym), fill=TEAL, width=5, head=14)

    # Stage 5: Output & consensus update
    dr.rounded_rectangle([1494, y_top, 1776, y_bot], radius=14, fill=NAVY, outline=NAVY, width=3)
    text_center(dr, 1635, y_top + 54, '5. 输出与记录更新', font(True, 21), WHITE)
    text_center(dr, 1635, y_top + 108, '输出当前帧跨视角配对', font(False, 18), (226, 232, 240))
    text_center(dr, 1635, y_top + 148, '仅用两解共同支持的', font(False, 18), (153, 246, 228))
    text_center(dr, 1635, y_top + 178, '可靠配对更新配对记录', font(False, 18), (153, 246, 228))

    # ---- BOTTOM SIDE-LINE: Association pair memory (enters AFTER candidate graph freeze) ----
    dr.rounded_rectangle([940, 526, 1600, 646], radius=14, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 1270, 558, '支线二：车辆配对记录（第 4.3.1 节与第 4.4.2 节）', font(True, 20), BLUE)
    text_center(dr, 1270, 594, '清理过期条目并在严重冲突时暂停使用，仅为冻结候选提供参考', font(False, 18), INK)
    text_center(dr, 1270, 624, '由步骤 5 筛选出的共识配对写回更新', font(False, 16), SLATE)

    # Connect Pair Memory UP into Stage 4, and Stage 5 feedback DOWN to Pair Memory
    draw_dashed_arrow(dr, (1259, 524), (1259, y_bot + 4), fill=BLUE, width=4, head=12)
    dr.line([(1635, y_bot + 2), (1635, 586)], fill=TEAL, width=4)
    draw_dashed_arrow(dr, (1635, 586), (1604, 586), fill=TEAL, width=4, head=12)

    # Bottom-left note clarifying scope
    dr.rounded_rectangle([24, 526, 896, 646], radius=14, fill=CARD_BG, outline=BORDER, width=2)
    dr.text((48, 548), '两类历史分工说明：', font=font(True, 19), fill=NAVY)
    dr.text((48, 582), '· 位置校准记录在确定当帧候选前按需复用，解决稀疏帧整体偏移恢复问题；', font=font(False, 18), fill=INK)
    dr.text((48, 612), '· 配对记录在候选与原得分冻结后限权介入，单步代价约束从此处开始计算。', font=font(False, 18), fill=INK)

    im.save(OUT / 'fig4-1_budget_st_architecture.png', dpi=(300, 300))


def make_fig4_2a() -> None:
    """图 4-2 固定权重历史引发的错配累积: strictly explains how ID swap causes erroneous records to persist (no experiment counts)."""
    W, H = 1600, 310
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle([20, 18, W - 20, H - 18], radius=16, fill=RED_BG, outline=RED, width=2)

    steps = [
        ('1. 单侧跟踪发生编号互换', '车辆交汇或遮挡重现后', '某一端相邻两车编号认混'),
        ('2. 旧配对指向错误车辆', '固定权重持续叠加旧记录', '压过当前帧清晰的位置证据'),
        ('3. 当前帧产生误配', '原本可正确配对的车辆', '被旧记录带偏形成错误配对'),
        ('4. 错配结果写回记录库', '错误配对被当作最新记录', '在后续帧中继续干扰判断'),
    ]
    xs = [46, 430, 814, 1198]
    bw, bh, y0 = 354, 198, 42
    for i, (t, l1, l2) in enumerate(steps):
        x0 = xs[i]
        dr.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=12, fill=WHITE, outline=RED, width=2)
        dr.rounded_rectangle([x0, y0, x0 + bw, y0 + 52], radius=12, fill=(254, 226, 226))
        dr.rectangle([x0, y0 + 38, x0 + bw, y0 + 52], fill=(254, 226, 226))
        text_center(dr, x0 + bw / 2, y0 + 26, t, font(True, 20), RED)
        text_center(dr, x0 + bw / 2, y0 + 106, l1, font(False, 19), INK)
        text_center(dr, x0 + bw / 2, y0 + 148, l2, font(False, 19), INK)
        if i < 3:
            draw_arrow(dr, (x0 + bw + 6, y0 + bh // 2), (xs[i + 1] - 6, y0 + bh // 2), fill=RED, width=4, head=12)

    # Feedback arrow showing error persistence
    dr.line([(1375, y0 + bh + 2), (1375, 268)], fill=RED, width=3)
    dr.line([(1375, 268), (607, 268)], fill=RED, width=3)
    draw_dashed_arrow(dr, (607, 268), (607, y0 + bh + 4), fill=RED, width=3, head=10)
    dr.rounded_rectangle([858, 250, 1126, 286], radius=8, fill=RED_BG)
    text_center(dr, 992, 268, '错误记录留在历史库中继续传递', font(True, 18), RED)

    im.save(OUT / 'fig4-2a_fixed_weight_error_loop.png', dpi=(300, 300))


def make_fig4_2b() -> None:
    """图 4-3 历史限权与安全更新流程: strictly '计算权重 -> 得到配对 -> 筛选更新' (no thresholds/formulas)."""
    W, H = 1600, 290
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle([20, 18, W - 20, H - 18], radius=16, fill=TEAL_BG, outline=TEAL, width=2)

    steps = [
        ('1. 建立当帧无历史基准', '在冻结候选集合上先求基准解', '统计与基准解冲突的旧记录总量'),
        ('2. 动态计算历史权重', '外部冲突越多，历史权重越低', '限制原匹配得分的单步下降幅度'),
        ('3. 求解当帧最终配对', '将限权后的旧记录加入配对求解', '在参考历史与尊重当帧间保持平衡'),
        ('4. 筛选共识并更新记录', '仅两解共同选中且具明确优势的', '配对写入记录库，并清理旧冲突'),
    ]
    xs = [46, 430, 814, 1198]
    bw, bh, y0 = 354, 210, 40
    for i, (t, l1, l2) in enumerate(steps):
        x0 = xs[i]
        dr.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=12, fill=WHITE, outline=TEAL, width=2)
        dr.rounded_rectangle([x0, y0, x0 + bw, y0 + 52], radius=12, fill=(204, 251, 241))
        dr.rectangle([x0, y0 + 38, x0 + bw, y0 + 52], fill=(204, 251, 241))
        text_center(dr, x0 + bw / 2, y0 + 26, t, font(True, 20), TEAL)
        text_center(dr, x0 + bw / 2, y0 + 110, l1, font(False, 19), INK)
        text_center(dr, x0 + bw / 2, y0 + 156, l2, font(False, 19), INK)
        if i < 3:
            draw_arrow(dr, (x0 + bw + 6, y0 + bh // 2), (xs[i + 1] - 6, y0 + bh // 2), fill=TEAL, width=4, head=12)

    im.save(OUT / 'fig4-2b_budget_safe_update_flow.png', dpi=(300, 300))


def main() -> None:
    make_fig3_1()
    make_fig3_2a()
    make_fig3_2b()
    make_fig3_3a()
    make_fig3_3b()
    make_fig4_1()
    make_fig4_2a()
    make_fig4_2b()
    for name in (
        'fig3-1_vfm_rc_re_architecture.png', 'fig3-2a_pose_calibration_flow.png',
        'fig3-2b_safety_gate_disambiguation.png', 'fig3-3a_vfm_crop_extraction.png',
        'fig3-3b_dualsm_normalization.png', 'fig4-1_budget_st_architecture.png',
        'fig4-2a_fixed_weight_error_loop.png', 'fig4-2b_budget_safe_update_flow.png',
    ):
        im = Image.open(OUT / name)
        assert im.mode == 'RGB'
        print(f'OK: {name} ({im.size}, {im.mode})')


if __name__ == '__main__':
    main()
