#!/usr/bin/env python3
"""Generate clean, plain-Chinese, publication-quality Chapter 1 figures (300 DPI RGB PNG)."""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path('/root/rjy/thesis_v1/figures')
FONT_BOLD = '/tmp/thesis_fonts/ThesisSansSC-Bold.otf'
FONT_REG = '/tmp/thesis_fonts/ThesisSansSC-Regular.otf'

WHITE = (255, 255, 255)
NAVY = (24, 52, 92)
BLUE = (37, 99, 235)
BLUE_BG = (239, 246, 255)
TEAL = (13, 148, 136)
TEAL_BG = (240, 253, 250)
ORANGE = (217, 119, 6)
ORANGE_BG = (255, 251, 235)
RED = (185, 28, 28)
RED_BG = (254, 242, 242)
SLATE = (71, 85, 105)
INK = (30, 41, 59)
BORDER = (203, 213, 225)
CARD_BG = (248, 250, 252)


def font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def text_center(dr: ImageDraw.ImageDraw, cx: int, cy: int, txt: str, fnt, fill):
    bb = dr.textbbox((0, 0), txt, font=fnt)
    dr.text((cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2), txt, font=fnt, fill=fill)


def draw_arrow(dr: ImageDraw.ImageDraw, p0, p1, fill=NAVY, width=4, head=13):
    x0, y0 = p0
    x1, y1 = p1
    ang = math.atan2(y1 - y0, x1 - x0)
    bx = x1 - head * math.cos(ang)
    by = y1 - head * math.sin(ang)
    dr.line([(x0, y0), (bx, by)], fill=fill, width=width)
    left = (bx - head * 0.52 * math.sin(ang), by + head * 0.52 * math.cos(ang))
    right = (bx + head * 0.52 * math.sin(ang), by - head * 0.52 * math.cos(ang))
    dr.polygon([(x1, y1), left, right], fill=fill)


def draw_dashed(dr: ImageDraw.ImageDraw, p0, p1, fill=RED, width=3, dash=10, gap=7):
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    cur = 0.0
    while cur < dist:
        nxt = min(cur + dash, dist)
        dr.line([(x0 + ux * cur, y0 + uy * cur), (x0 + ux * nxt, y0 + uy * nxt)], fill=fill, width=width)
        cur += dash + gap


def draw_car_top(dr: ImageDraw.ImageDraw, cx: int, cy: int, color, w=34, h=18):
    dr.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=5, fill=color, outline=NAVY, width=2)
    dr.rounded_rectangle([cx - w // 5, cy - h // 3, cx + w // 4, cy + h // 3], radius=2, fill=WHITE)


def make_fig1_2_review_calib() -> None:
    """图 1-2 空地协同感知与空间位置校准的典型路线 (Pure domain overview, NO '本文定位')."""
    W, H = 1600, 560
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Left Card: (a) Feature / Point Cloud Alignment
    dr.rounded_rectangle([36, 30, 774, 530], radius=18, fill=BLUE_BG, outline=BLUE, width=3)
    dr.rounded_rectangle([36, 30, 774, 96], radius=18, fill=BLUE)
    dr.rectangle([36, 78, 774, 96], fill=BLUE)
    text_center(dr, 405, 63, '（a）传输特征图或点云进行协同对齐', font(True, 24), WHITE)

    dr.rounded_rectangle([68, 122, 742, 314], radius=14, fill=WHITE, outline=BORDER, width=2)
    # Dense grid on left
    gx0, gy0 = 112, 152
    for r in range(5):
        for c in range(6):
            shade = (147, 197, 253) if (r + c) % 2 == 0 else (96, 165, 250)
            dr.rectangle([gx0 + c * 22, gy0 + r * 22, gx0 + c * 22 + 18, gy0 + r * 22 + 18], fill=shade)
    text_center(dr, 177, 286, '稠密点云 / 特征图', font(True, 19), BLUE)
    draw_arrow(dr, (268, 208), (434, 208), fill=RED, width=5, head=14)
    text_center(dr, 350, 178, '无线通信传输', font(True, 18), RED)
    text_center(dr, 350, 236, '数据量大、带宽吃紧', font(False, 17), RED)
    dr.rounded_rectangle([448, 158, 706, 260], radius=14, fill=BLUE_BG, outline=BLUE, width=2)
    text_center(dr, 577, 194, '特征层面融合与对齐', font(True, 20), NAVY)
    text_center(dr, 577, 230, '如 Where2comm、CoAlign', font(False, 17), SLATE)

    dr.text((74, 344), '主要特点：', fill=BLUE, font=font(True, 21))
    dr.text((184, 344), '借助丰富的底层图像或点云细节，缓解定位误差。', fill=INK, font=font(False, 20))
    dr.text((74, 404), '现有局限：', fill=RED, font=font(True, 21))
    dr.text((184, 404), '平台间需要持续传输高维特征图或原始点云，无线', fill=INK, font=font(False, 20))
    dr.text((184, 438), '带宽与时延压力大，难以直接用于只传车辆框的轻', fill=INK, font=font(False, 20))
    dr.text((184, 472), '量协同场景。', fill=INK, font=font(False, 20))

    # Right Card: (b) Geometric Point-Set Registration
    dr.rounded_rectangle([826, 30, 1564, 530], radius=18, fill=ORANGE_BG, outline=ORANGE, width=3)
    dr.rounded_rectangle([826, 30, 1564, 96], radius=18, fill=ORANGE)
    dr.rectangle([826, 78, 1564, 96], fill=ORANGE)
    text_center(dr, 1195, 63, '（b）面向稠密点云的几何刚体配准', font(True, 24), WHITE)

    dr.rounded_rectangle([858, 122, 1532, 314], radius=14, fill=WHITE, outline=BORDER, width=2)
    # Dense point cloud dots
    pts = [(920, 165), (960, 150), (1005, 170), (940, 200), (985, 205), (915, 235), (965, 245), (1020, 230), (1040, 190)]
    for px, py in pts:
        dr.ellipse([px - 7, py - 7, px + 7, py + 7], fill=ORANGE)
    text_center(dr, 976, 286, '稠密三维点云（点数多）', font(True, 19), ORANGE)
    draw_arrow(dr, (1080, 208), (1236, 208), fill=RED, width=5, head=14)
    text_center(dr, 1158, 178, '搬到道路目标级', font(True, 18), RED)
    text_center(dr, 1158, 236, '车辆极少、杂波多', font(False, 17), RED)
    # Sparse 2-3 vehicles
    dr.ellipse([1310, 172, 1334, 196], fill=RED)
    dr.ellipse([1422, 224, 1446, 248], fill=RED)
    draw_dashed(dr, (1334, 186), (1422, 234), fill=RED, width=3)
    text_center(dr, 1378, 286, '仅 2–3 辆车难成团、易算歪', font(True, 19), RED)

    dr.text((864, 344), '主要特点：', fill=ORANGE, font=font(True, 21))
    dr.text((974, 344), '只用空间点坐标即可估计旋转平移（如 ICP、MAC）。', fill=INK, font=font(False, 20))
    dr.text((864, 404), '现有局限：', fill=RED, font=font(True, 21))
    dr.text((974, 404), '原本针对成千上万个点设计；目标数量极少、偏航', fill=INK, font=font(False, 20))
    dr.text((974, 438), '角较大或高空高度误差大时，容易陷入错解或漏采', fill=INK, font=font(False, 20))
    dr.text((974, 472), '正确对应。', fill=INK, font=font(False, 20))

    im.save(OUT / 'fig1-2_review_calib_routes.png', dpi=(300, 300))


def make_fig1_3_review_match_limits() -> None:
    """图 1-3 现有跨视角目标匹配方法的局限 (Standalone plain figure, NO parentheticals, NO '本文思路')."""
    W, H = 1600, 520
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Left: (a) Position-distance matching
    dr.rounded_rectangle([36, 30, 774, 490], radius=18, fill=CARD_BG, outline=NAVY, width=3)
    dr.rounded_rectangle([36, 30, 774, 94], radius=18, fill=NAVY)
    dr.rectangle([36, 76, 774, 94], fill=NAVY)
    text_center(dr, 405, 62, '（a）直接按位置距离配对的局限', font(True, 23), WHITE)

    dr.rounded_rectangle([68, 120, 742, 326], radius=14, fill=WHITE, outline=BORDER, width=2)
    g_pts = [(160, 238), (320, 266), (470, 224)]
    a_pts = [(265, 198), (425, 226), (575, 188)]
    for (gx, gy), (ax, ay) in zip(g_pts, a_pts):
        draw_dashed(dr, (gx, gy), (ax, ay), fill=RED, width=3)
        dr.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], fill=BLUE, outline=NAVY, width=2)
        dr.rectangle([ax - 13, ay - 13, ax + 13, ay + 13], fill=ORANGE, outline=NAVY, width=2)
    text_center(dr, 405, 146, '无人机坐标整体偏出几米 → 同一辆车间距拉大', font(True, 19), RED)
    text_center(dr, 405, 304, '蓝圆：地面报出的车辆位置      橙方：空中报出的车辆位置', font(False, 17), SLATE)

    dr.text((74, 354), '代表方法：', fill=NAVY, font=font(True, 20))
    dr.text((184, 354), '直接匈牙利匹配、最优传输、传统图匹配等。', fill=INK, font=font(False, 19))
    dr.text((74, 400), '实际短板：', fill=RED, font=font(True, 20))
    dr.text((184, 400), '一旦坐标整体错开，同一辆车距离超出门限而被大量', fill=INK, font=font(False, 19))
    dr.text((184, 434), '漏配；单侧干扰车多时，也容易把无关车辆错配进去。', fill=INK, font=font(False, 19))

    # Right: (b) Pure appearance matching
    dr.rounded_rectangle([826, 30, 1564, 490], radius=18, fill=CARD_BG, outline=TEAL, width=3)
    dr.rounded_rectangle([826, 30, 1564, 94], radius=18, fill=TEAL)
    dr.rectangle([826, 76, 1564, 94], fill=TEAL)
    text_center(dr, 1195, 62, '（b）单靠图像外观识别的局限', font(True, 23), WHITE)

    dr.rounded_rectangle([858, 120, 1532, 326], radius=14, fill=WHITE, outline=BORDER, width=2)
    # Top-down crop box
    dr.rounded_rectangle([896, 156, 1084, 286], radius=12, fill=ORANGE_BG, outline=ORANGE, width=3)
    text_center(dr, 990, 194, '无人机俯拍画面', font(True, 20), ORANGE)
    text_center(dr, 990, 232, '只看到车顶轮廓', font(False, 18), INK)
    text_center(dr, 990, 260, '画面较小易模糊', font(False, 17), SLATE)

    # Dashed "?" links to two similar street cars
    draw_dashed(dr, (1088, 200), (1256, 176), fill=RED, width=3)
    draw_dashed(dr, (1088, 240), (1256, 262), fill=RED, width=3)
    text_center(dr, 1172, 220, '视角差大\n难以分辨', font(True, 18), RED)

    dr.rounded_rectangle([1262, 138, 1498, 212], radius=12, fill=BLUE_BG, outline=BLUE, width=2)
    text_center(dr, 1380, 165, '地面平拍车 A', font(True, 19), BLUE)
    text_center(dr, 1380, 193, '白色轿车（车头/侧面）', font(False, 17), SLATE)

    dr.rounded_rectangle([1262, 230, 1498, 304], radius=12, fill=BLUE_BG, outline=BLUE, width=2)
    text_center(dr, 1380, 257, '地面平拍车 B', font(True, 19), BLUE)
    text_center(dr, 1380, 285, '同款白色轿车（易混淆）', font(False, 17), SLATE)

    dr.text((864, 354), '代表方法：', fill=TEAL, font=font(True, 20))
    dr.text((974, 354), '跨视角车辆/行人重识别、跨视角图像特征匹配等。', fill=INK, font=font(False, 19))
    dr.text((864, 400), '实际短板：', fill=RED, font=font(True, 20))
    dr.text((974, 400), '强依赖清晰画面和场景微调；遇到没有图像、目标较', fill=INK, font=font(False, 19))
    dr.text((974, 434), '远模糊或同款同色车较多时，单靠外观很难配准。', fill=INK, font=font(False, 19))

    im.save(OUT / 'fig1-3_review_match_limits.png', dpi=(300, 300))


def make_fig1_4_review_track_limits() -> None:
    """图 1-4 连续帧目标关联中直接沿用历史记录的局限 (Pure field limitation, NO '本文思路')."""
    W, H = 1600, 390
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle([32, 24, 1568, 366], radius=18, fill=RED_BG, outline=RED, width=3)
    text_center(dr, 800, 62, '连续视频中直接沿用或固定权重叠加历史记录的常见失效过程', font(True, 24), RED)

    steps = [
        (64, '1. 前一帧正常配对', '空端车 A ↔ 地端车 1', '空端车 B ↔ 地端车 2', BLUE, BLUE_BG),
        (444, '2. 单侧编号意外互换', '车辆交汇或短暂遮挡后', '一侧把两车编号认反', ORANGE, ORANGE_BG),
        (824, '3. 强行套用旧记录', '旧记录压过当前位置判断', '把本来清楚的当前帧配错', RED, WHITE),
        (1204, '4. 错配继续污染后帧', '错误结果被写回历史记录', '后续多帧跟着一起配错', RED, WHITE),
    ]
    for sx, t1, t2, t3, acc, bg in steps:
        dr.rounded_rectangle([sx, 102, sx + 332, 264], radius=14, fill=bg, outline=acc, width=3)
        text_center(dr, sx + 166, 138, t1, font(True, 21), acc)
        text_center(dr, sx + 166, 186, t2, font(False, 19), INK)
        text_center(dr, sx + 166, 224, t3, font(False, 19), SLATE)
    for x0 in [398, 778, 1158]:
        draw_arrow(dr, (x0, 183), (x0 + 42, 183), fill=RED, width=5, head=13)

    dr.rounded_rectangle([140, 292, 1460, 344], radius=12, fill=WHITE, outline=BORDER, width=2)
    text_center(dr, 800, 318, '局限小结：现有启发式沿用方式缺少对“旧记录最多能改变当前帧多少判断”的限制，出错后容易持续扩散', font(True, 19), NAVY)

    im.save(OUT / 'fig1-4_review_track_limits.png', dpi=(300, 300))


def make_fig1_5_challenge1() -> None:
    """图 1-5 空地视野范围不同与单侧干扰车辆示意 (100% plain Chinese, ZERO jargon)."""
    W, H = 1600, 500
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle([36, 28, 960, 472], radius=18, fill=CARD_BG, outline=BORDER, width=3)
    text_center(dr, 498, 66, '空地两端视野范围不对称示意图', font(True, 23), NAVY)

    # Ground circle (left)
    dr.ellipse([104, 114, 496, 412], fill=(239, 246, 255), outline=BLUE, width=4)
    # UAV circle (right, larger)
    dr.ellipse([366, 94, 868, 434], fill=None, outline=TEAL, width=4)

    text_center(dr, 242, 164, '地面车辆视野', font(True, 21), BLUE)
    text_center(dr, 686, 142, '无人机高空视野', font(True, 21), TEAL)
    text_center(dr, 430, 186, '共同看到', font(True, 18), TEAL)

    # Ground-only cars
    for px, py in [(200, 238), (245, 314), (175, 344)]:
        dr.ellipse([px - 14, py - 14, px + 14, py + 14], fill=BLUE, outline=NAVY, width=2)
    # Co-visible pairs (cleanly inside lens)
    for px, py in [(412, 234), (424, 286), (414, 338)]:
        dr.ellipse([px - 13, py - 13, px + 13, py + 13], fill=BLUE, outline=NAVY, width=2)
        dr.rectangle([px + 12, py - 12, px + 36, py + 12], fill=ORANGE, outline=NAVY, width=2)
    # UAV-only cars
    for px, py in [(600, 200), (725, 230), (650, 305), (765, 340), (575, 365)]:
        dr.rectangle([px - 13, py - 13, px + 13, py + 13], fill=ORANGE, outline=NAVY, width=2)

    text_center(dr, 498, 446, '蓝圆：地面检测到的车辆      橙方：无人机检测到的车辆（大量仅在单侧出现）', font(False, 18), SLATE)

    # Right explanation boxes (plain!)
    dr.rounded_rectangle([1010, 62, 1564, 236], radius=16, fill=RED_BG, outline=RED, width=3)
    text_center(dr, 1287, 104, '直接全部配对的后果', font(True, 23), RED)
    text_center(dr, 1287, 152, '两端看到的车辆数经常相差悬殊', font(False, 20), INK)
    text_center(dr, 1287, 192, '硬凑配对会把单侧独有车辆大量配错', font(False, 20), INK)

    dr.rounded_rectangle([1010, 268, 1564, 442], radius=16, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 1287, 310, '实际场景的核心要求', font(True, 23), TEAL)
    text_center(dr, 1287, 358, '事先不知道双方共同看到了几辆车', font(False, 20), INK)
    text_center(dr, 1287, 398, '必须允许找不到对应的车辆保持未配对', font(False, 20), INK)

    draw_arrow(dr, (966, 250), (1004, 250), fill=NAVY, width=5, head=13)
    im.save(OUT / 'fig1-5_challenge1_asymmetry.png', dpi=(300, 300))


def make_fig1_6_challenge2() -> None:
    """图 1-6 无人机定位整体偏移对目标配对的影响示意 (ZERO formulas, ZERO SE(2)/4.0m/1.40m)."""
    W, H = 1600, 500
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Left (a): Overall shift breaks nearest matching
    dr.rounded_rectangle([36, 28, 764, 472], radius=18, fill=RED_BG, outline=RED, width=3)
    text_center(dr, 400, 66, '（a）整体偏移导致直接按距离配对失效', font(True, 23), RED)

    g = [(150, 210), (265, 165), (215, 320)]
    a = [(420, 235), (545, 205), (470, 345)]
    for i, ((gx, gy), (ax, ay)) in enumerate(zip(g, a), 1):
        draw_dashed(dr, (gx, gy), (ax, ay), fill=RED, width=3)
        dr.ellipse([gx - 15, gy - 15, gx + 15, gy + 15], fill=BLUE, outline=NAVY, width=2)
        dr.text((gx - 42, gy - 12), f'地{i}', fill=BLUE, font=font(True, 18))
        dr.rectangle([ax - 14, ay - 14, ax + 14, ay + 14], fill=ORANGE, outline=NAVY, width=2)
        dr.text((ax + 20, ay - 12), f'空{i}', fill=ORANGE, font=font(True, 18))

    dr.rounded_rectangle([88, 394, 712, 446], radius=12, fill=WHITE, outline=RED, width=2)
    text_center(dr, 400, 420, '整体平移与转动后，同一辆车错开数米，直接找最近车会大量漏配', font(True, 18), RED)

    draw_arrow(dr, (774, 250), (826, 250), fill=TEAL, width=5, head=13)

    # Right (b): Relative inter-car distance stays unchanged + sparse/drift-free dilemma
    dr.rounded_rectangle([836, 28, 1564, 472], radius=18, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 1200, 66, '（b）同侧车距不变线索与稀疏帧难题', font(True, 23), TEAL)

    # Ground triangle
    gt = [(930, 205), (1075, 160), (1025, 310)]
    dr.polygon(gt, fill=(219, 234, 254), outline=BLUE, width=4)
    for gx, gy in gt:
        dr.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], fill=BLUE, outline=NAVY, width=2)
    text_center(dr, 1005, 134, '地端车距关系', font(True, 19), BLUE)

    # UAV triangle (shifted + rotated, same shape)
    at = [(1265, 215), (1415, 195), (1345, 330)]
    dr.polygon(at, fill=(254, 243, 199), outline=ORANGE, width=4)
    for ax, ay in at:
        dr.rectangle([ax - 13, ay - 13, ax + 13, ay + 13], fill=ORANGE, outline=NAVY, width=2)
    text_center(dr, 1345, 152, '空端车距关系（形状不变）', font(True, 19), ORANGE)

    dr.rounded_rectangle([872, 376, 1528, 450], radius=12, fill=WHITE, outline=TEAL, width=2)
    text_center(dr, 1200, 399, '难题：画面里只共同看到 1–2 辆车时，车距线索严重不足；', font(True, 18), INK)
    text_center(dr, 1200, 429, '而原本没有偏移的帧若强行校准，又会把正确位置拉偏', font(False, 18), SLATE)

    im.save(OUT / 'fig1-6_challenge2_drift.png', dpi=(300, 300))


def make_fig1_7_challenge3() -> None:
    """图 1-7 密集并排车流下的相邻目标混淆示意 (ZERO formulas/eps/jargon)."""
    W, H = 1600, 480
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle([36, 28, 960, 452], radius=18, fill=CARD_BG, outline=BORDER, width=3)
    text_center(dr, 498, 66, '多车道并排行驶时的相邻目标位置混淆', font(True, 23), NAVY)

    # Road rectangle
    dr.rounded_rectangle([80, 106, 916, 366], radius=12, fill=(241, 245, 249), outline=BORDER, width=2)
    draw_dashed(dr, (100, 236), (896, 236), fill=WHITE, width=5, dash=22, gap=16)

    # 4 cars: top-left, top-right, bottom-left, bottom-right
    g1, a1 = (240, 168), (305, 186)
    g3, a3 = (240, 304), (305, 286)
    g2, a2 = (615, 168), (680, 178)
    g4, a4 = (615, 304), (680, 294)

    # Cross mismatch red dashed
    draw_dashed(dr, g1, a3, fill=RED, width=4)
    draw_dashed(dr, g3, a1, fill=RED, width=4)
    # Correct green solid
    for gp, ap in [(g1, a1), (g3, a3), (g2, a2), (g4, a4)]:
        dr.line([gp, ap], fill=TEAL, width=5)
    for lbl, (gx, gy) in [('地1', g1), ('地2', g2), ('地3', g3), ('地4', g4)]:
        dr.ellipse([gx - 15, gy - 15, gx + 15, gy + 15], fill=BLUE, outline=NAVY, width=2)
        dr.text((gx - 52, gy - 12), lbl, fill=BLUE, font=font(True, 18))
    for lbl, (ax, ay) in [('空1', a1), ('空2', a2), ('空3', a3), ('空4', a4)]:
        dr.rectangle([ax - 14, ay - 14, ax + 14, ay + 14], fill=ORANGE, outline=NAVY, width=2)
        dr.text((ax + 22, ay - 12), lbl, fill=ORANGE, font=font(True, 18))

    text_center(dr, 498, 410, '绿实线：正确配法       红虚线：交叉错配（两套配法的总距离非常接近）', font(True, 18), SLATE)

    draw_arrow(dr, (966, 240), (1006, 240), fill=NAVY, width=5, head=13)

    dr.rounded_rectangle([1012, 56, 1564, 224], radius=16, fill=ORANGE_BG, outline=ORANGE, width=3)
    text_center(dr, 1288, 96, '单看位置难以区分', font(True, 22), ORANGE)
    text_center(dr, 1288, 142, '车辆排布整齐且检测框略有抖动时', font(False, 19), INK)
    text_center(dr, 1288, 178, '多种配法的距离总和几乎没有差别', font(False, 19), INK)

    dr.rounded_rectangle([1012, 256, 1564, 424], radius=16, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 1288, 296, '借助外观也存在视角差', font(True, 22), BLUE)
    text_center(dr, 1288, 342, '高空俯拍与地面平拍角度相差极大', font(False, 19), INK)
    text_center(dr, 1288, 378, '画面模糊或同款同色车多时仍易看走眼', font(False, 19), INK)

    im.save(OUT / 'fig1-7_challenge3_ambiguity.png', dpi=(300, 300))


def make_fig1_8_challenge4() -> None:
    """图 1-8 连续视频中短暂漏检与单侧编号互换的两难示意 (ZERO jargon/formulas)."""
    W, H = 1600, 490
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Top row: Why we want history
    dr.rounded_rectangle([36, 24, 1564, 210], radius=16, fill=TEAL_BG, outline=TEAL, width=3)
    text_center(dr, 255, 60, '需要借用历史记录的情况', font(True, 22), TEAL)
    top_steps = [
        (68, '前帧已配对成功', '记住两端哪两个编号是同一车'),
        (578, '短暂遮挡或漏检', '某辆车消失一两帧后再次出现'),
        (1088, '旧记录帮忙接上', '参考近期记录尽快恢复正确配对'),
    ]
    for sx, t1, t2 in top_steps:
        dr.rounded_rectangle([sx, 90, sx + 440, 184], radius=12, fill=WHITE, outline=TEAL, width=2)
        text_center(dr, sx + 220, 120, t1, font(True, 20), NAVY)
        text_center(dr, sx + 220, 156, t2, font(False, 18), SLATE)
    draw_arrow(dr, (512, 137), (572, 137), fill=TEAL, width=5, head=13)
    draw_arrow(dr, (1022, 137), (1082, 137), fill=TEAL, width=5, head=13)

    # Bottom row: Risk of trusting history blindly
    dr.rounded_rectangle([36, 236, 1564, 422], radius=16, fill=RED_BG, outline=RED, width=3)
    text_center(dr, 255, 272, '盲目相信历史记录的风险', font(True, 22), RED)
    bot_steps = [
        (68, '单侧编号意外互换', '交汇或遮挡后把相邻两车认反'),
        (578, '旧记录带偏当前帧', '过强的旧记录压过当前位置证据'),
        (1088, '错误向后续帧蔓延', '错配结果不断回写并持续影响后帧'),
    ]
    for sx, t1, t2 in bot_steps:
        dr.rounded_rectangle([sx, 302, sx + 440, 396], radius=12, fill=WHITE, outline=RED, width=2)
        text_center(dr, sx + 220, 332, t1, font(True, 20), RED)
        text_center(dr, sx + 220, 368, t2, font(False, 18), SLATE)
    draw_arrow(dr, (512, 349), (572, 349), fill=RED, width=5, head=13)
    draw_arrow(dr, (1022, 349), (1082, 349), fill=RED, width=5, head=13)

    text_center(dr, 800, 458, '核心难关：既要利用近期记录缓解短暂漏检，又要管住旧记录出错时对当前判断的影响', font(True, 20), NAVY)
    im.save(OUT / 'fig1-8_challenge4_idswap.png', dpi=(300, 300))


def make_fig1_9_roadmap() -> None:
    """图 1-9 本文总体技术路线 (High-level, plain-Chinese, ZERO low-level jargon)."""
    W, H = 1600, 780
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Row 1: Ch1
    dr.rounded_rectangle([40, 26, 1560, 124], radius=16, fill=CARD_BG, outline=NAVY, width=3)
    dr.rounded_rectangle([40, 26, 330, 124], radius=16, fill=NAVY)
    dr.rectangle([300, 26, 330, 124], fill=NAVY)
    text_center(dr, 185, 62, '第 1 章　绪论', font(True, 23), WHITE)
    text_center(dr, 185, 96, '背景与问题提出', font(False, 18), (203, 213, 225))
    text_center(dr, 945, 58, '研究目标：实现准确、稳定的空地跨视角目标配对', font(True, 22), NAVY)
    text_center(dr, 945, 96, '明确应用场景与研究意义  ·  梳理国内外研究现状  ·  提炼单帧与连续帧四项核心难题', font(False, 19), SLATE)

    draw_arrow(dr, (800, 126), (800, 162), fill=NAVY, width=4, head=12)

    # Row 2: Ch2
    dr.rounded_rectangle([40, 166, 1560, 258], radius=16, fill=CARD_BG, outline=SLATE, width=2)
    dr.rounded_rectangle([40, 166, 330, 258], radius=16, fill=SLATE)
    dr.rectangle([300, 166, 330, 258], fill=SLATE)
    text_center(dr, 185, 198, '第 2 章　相关理论', font(True, 23), WHITE)
    text_center(dr, 185, 230, '基础概念与评测标准', font(False, 18), (226, 232, 240))
    pills = ['空地目标表示与配对', '位置、外观与历史三类线索', '实验数据集与评价指标']
    for idx, ptxt in enumerate(pills):
        px = 370 + idx * 392
        dr.rounded_rectangle([px, 186, px + 362, 238], radius=12, fill=WHITE, outline=BORDER, width=2)
        text_center(dr, px + 181, 212, ptxt, font(True, 19), INK)

    draw_arrow(dr, (420, 260), (420, 298), fill=BLUE, width=4, head=12)
    draw_arrow(dr, (1180, 260), (1180, 298), fill=TEAL, width=4, head=12)

    # Row 3: Ch3 (Left) & Ch4 (Right)
    dr.rounded_rectangle([40, 302, 760, 560], radius=16, fill=BLUE_BG, outline=BLUE, width=3)
    dr.rounded_rectangle([40, 302, 760, 362], radius=16, fill=BLUE)
    dr.rectangle([40, 344, 760, 362], fill=BLUE)
    text_center(dr, 400, 332, '第 3 章　基于空间关系的空地目标匹配方法', font(True, 22), WHITE)
    ch3_items = [
        '1. 利用同侧车距估计两端位置偏差，并检验校正是否可靠',
        '2. 有同步图像时，借助车辆外观辅助区分易混淆目标',
        '3. 开展消融实验与多场景对比实验，检验精度与耗时',
    ]
    for i, txt in enumerate(ch3_items):
        by = 382 + i * 54
        dr.rounded_rectangle([66, by, 734, by + 42], radius=10, fill=WHITE, outline=BORDER, width=2)
        dr.text((88, by + 10), txt, fill=INK, font=font(False, 19))

    # Arrow Ch3 -> Ch4
    draw_arrow(dr, (764, 430), (836, 430), fill=NAVY, width=5, head=13)
    text_center(dr, 800, 402, '逐帧输入', font(True, 17), NAVY)

    dr.rounded_rectangle([840, 302, 1560, 560], radius=16, fill=TEAL_BG, outline=TEAL, width=3)
    dr.rounded_rectangle([840, 302, 1560, 362], radius=16, fill=TEAL)
    dr.rectangle([840, 344, 1560, 362], fill=TEAL)
    text_center(dr, 1200, 332, '第 4 章　连续帧目标配对方法', font(True, 23), WHITE)
    ch4_items = [
        '1. 分开保存近期位置校准结果与车辆配对记录',
        '2. 旧记录与当前观测冲突时动态降权，只用可靠配对更新',
        '3. 开展串号测试、短暂缺失复见与跨场景实验验证稳定性',
    ]
    for i, txt in enumerate(ch4_items):
        by = 382 + i * 54
        dr.rounded_rectangle([866, by, 1534, by + 42], radius=10, fill=WHITE, outline=BORDER, width=2)
        dr.text((888, by + 10), txt, fill=INK, font=font(False, 19))

    draw_arrow(dr, (420, 562), (420, 600), fill=ORANGE, width=4, head=12)
    draw_arrow(dr, (1180, 562), (1180, 600), fill=ORANGE, width=4, head=12)

    # Row 4: Ch5
    dr.rounded_rectangle([40, 604, 1560, 676], radius=16, fill=ORANGE_BG, outline=ORANGE, width=3)
    dr.rounded_rectangle([40, 604, 330, 676], radius=16, fill=ORANGE)
    dr.rectangle([300, 604, 330, 676], fill=ORANGE)
    text_center(dr, 185, 640, '第 5 章　原型系统', font(True, 22), WHITE)
    text_center(dr, 945, 640, '空地目标配对本地回放原型：数据顺序回放  ·  配对结果直观对照  ·  记录导出与一致性测试', font(True, 20), INK)

    draw_arrow(dr, (800, 678), (800, 706), fill=NAVY, width=4, head=12)

    # Row 5: Ch6
    dr.rounded_rectangle([40, 708, 1560, 760], radius=14, fill=CARD_BG, outline=NAVY, width=2)
    text_center(dr, 800, 734, '第 6 章　总结与展望：归纳全文主要研究结论、说明现有限制并展望后续工作', font(True, 20), NAVY)

    im.save(OUT / 'fig1-7_research_roadmap.png', dpi=(300, 300))


def main() -> None:
    make_fig1_2_review_calib()
    make_fig1_3_review_match_limits()
    make_fig1_4_review_track_limits()
    make_fig1_5_challenge1()
    make_fig1_6_challenge2()
    make_fig1_7_challenge3()
    make_fig1_8_challenge4()
    make_fig1_9_roadmap()
    print('Generated all 8 plain-Chinese Chapter 1 figures cleanly!')


if __name__ == '__main__':
    main()
