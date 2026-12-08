#!/usr/bin/env python3
"""Generate 3 clean, plain-Chinese conceptual diagrams for the expanded Chapter 2 (300 DPI RGB PNG)."""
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


def make_fig2_0_obs_coord() -> None:
    """图 2-1 空地观测坐标统一与偏差来源示意"""
    W, H = 1600, 520
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Top row: UAV branch
    dr.rounded_rectangle([36, 30, 1030, 232], radius=16, fill=ORANGE_BG, outline=ORANGE, width=3)
    text_center(dr, 190, 62, '空端无人机观测链路', font(True, 22), ORANGE)
    uav_boxes = [
        (60, '高空俯拍传感器', '多路相机 / 机载定位'),
        (376, '独立目标检测', '输出车辆框、类别与位置'),
        (692, '转换到统一平面', '叠加定位与航向角误差'),
    ]
    for bx, t1, t2 in uav_boxes:
        dr.rounded_rectangle([bx, 90, bx + 280, 206], radius=12, fill=WHITE, outline=ORANGE, width=2)
        text_center(dr, bx + 140, 128, t1, font(True, 20), NAVY)
        text_center(dr, bx + 140, 168, t2, font(False, 17), SLATE)
    draw_arrow(dr, (342, 148), (372, 148), fill=ORANGE, width=4, head=12)
    draw_arrow(dr, (658, 148), (688, 148), fill=ORANGE, width=4, head=12)

    # Bottom row: Ground branch
    dr.rounded_rectangle([36, 260, 1030, 462], radius=16, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 190, 292, '地端车辆观测链路', font(True, 22), BLUE)
    gnd_boxes = [
        (60, '路面平视传感器', '车载相机 / 车载定位'),
        (376, '独立目标检测', '输出车辆框、类别与位置'),
        (692, '转换到统一平面', '近处清晰、遮挡区漏检'),
    ]
    for bx, t1, t2 in gnd_boxes:
        dr.rounded_rectangle([bx, 320, bx + 280, 436], radius=12, fill=WHITE, outline=BLUE, width=2)
        text_center(dr, bx + 140, 358, t1, font(True, 20), NAVY)
        text_center(dr, bx + 140, 398, t2, font(False, 17), SLATE)
    draw_arrow(dr, (342, 378), (372, 378), fill=BLUE, width=4, head=12)
    draw_arrow(dr, (658, 378), (688, 378), fill=BLUE, width=4, head=12)

    # Merge arrows into right unified card
    draw_arrow(dr, (1034, 148), (1120, 220), fill=ORANGE, width=5, head=13)
    draw_arrow(dr, (1034, 378), (1120, 290), fill=BLUE, width=5, head=13)

    dr.rounded_rectangle([1126, 76, 1564, 424], radius=18, fill=TEAL_BG, outline=TEAL, width=3)
    dr.rounded_rectangle([1126, 76, 1564, 138], radius=18, fill=TEAL)
    dr.rectangle([1126, 120, 1564, 138], fill=TEAL)
    text_center(dr, 1345, 107, '统一参考平面下的输入差异', font(True, 21), WHITE)

    notes = [
        ('1. 视野部分重叠', '两端各含只在一侧可见的车辆'),
        ('2. 整体位置偏差', '空端常出现整体平移与水平转动'),
        ('3. 独立局部编号', '两端编号互不连通、需跨端配对'),
    ]
    for idx, (nt1, nt2) in enumerate(notes):
        ny = 160 + idx * 82
        dr.rounded_rectangle([1152, ny, 1538, ny + 68], radius=10, fill=WHITE, outline=BORDER, width=2)
        text_center(dr, 1345, ny + 22, nt1, font(True, 19), NAVY)
        text_center(dr, 1345, ny + 48, nt2, font(False, 17), SLATE)

    text_center(dr, 800, 494, '两端各自完成检测并投到同一路面参考平面后，跨视角目标匹配负责判别哪些观测指向同一辆车', font(True, 18), SLATE)
    im.save(OUT / 'fig2-0_obs_coord_pipeline.png', dpi=(300, 300))


def make_fig2_3b_appearance_pipeline() -> None:
    """图 2-4 跨视角外观特征提取与相似度比较基本流程"""
    W, H = 1600, 430
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    stages = [
        (36, 326, '1. 局部车辆裁剪', '从检测框获取车辆小图', '空端俯拍小图\n地端平拍小图', ORANGE, ORANGE_BG),
        (430, 340, '2. 视觉特征编码', '转为固定长度特征向量', '提取颜色、轮廓与\n局部部件纹理信息', BLUE, BLUE_BG),
        (838, 330, '3. 特征归一化与度量', '计算两两外观相似度', '消除向量长度影响\n用余弦夹角衡量相似', TEAL, TEAL_BG),
        (1236, 328, '4. 跨视角候选排序', '筛选外观最相近车辆', '辅助区分近邻目标\n易受视角差与模糊影响', NAVY, CARD_BG),
    ]
    for sx, sw, t1, t2, t3, acc, bg in stages:
        dr.rounded_rectangle([sx, 48, sx + sw, 336], radius=16, fill=bg, outline=acc, width=3)
        dr.rounded_rectangle([sx, 48, sx + sw, 108], radius=16, fill=acc)
        dr.rectangle([sx, 90, sx + sw, 108], fill=acc)
        text_center(dr, sx + sw // 2, 78, t1, font(True, 21), WHITE)
        text_center(dr, sx + sw // 2, 146, t2, font(True, 19), INK)
        dr.rounded_rectangle([sx + 22, 180, sx + sw - 22, 308], radius=12, fill=WHITE, outline=BORDER, width=2)
        lines = t3.split('\n')
        text_center(dr, sx + sw // 2, 224, lines[0], font(False, 19), SLATE)
        text_center(dr, sx + sw // 2, 264, lines[1], font(False, 19), SLATE)

    draw_arrow(dr, (366, 192), (424, 192), fill=NAVY, width=5, head=13)
    draw_arrow(dr, (774, 192), (832, 192), fill=NAVY, width=5, head=13)
    draw_arrow(dr, (1172, 192), (1230, 192), fill=NAVY, width=5, head=13)

    dr.rounded_rectangle([140, 360, 1460, 408], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    text_center(dr, 800, 384, '外观特征比较的是“是否为同一辆车”，在存在剧烈视角差、远距模糊或同色车较多时，常需与位置线索配合使用', font(True, 18), NAVY)
    im.save(OUT / 'fig2-3b_appearance_pipeline.png', dpi=(300, 300))


def make_fig2_4a_mot_loop() -> None:
    """图 2-6 单视角多目标跟踪基本流程与常见串号成因"""
    W, H = 1600, 490
    im = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(im)

    # Top container: Tracking-by-Detection loop
    dr.rounded_rectangle([36, 26, 1564, 248], radius=18, fill=BLUE_BG, outline=BLUE, width=3)
    text_center(dr, 800, 60, '（a）单视角“先检测、再跟踪”基本工作循环', font(True, 22), BLUE)

    boxes = [
        (68, '当前帧目标检测', '输出本帧全部候选框'),
        (448, '已有轨迹状态预测', '按速度推算当前位置'),
        (828, '帧间数据关联', '将检测框配给对应轨迹'),
        (1208, '轨迹生命周期管理', '更新、新建或结束轨迹'),
    ]
    for bx, t1, t2 in boxes:
        dr.rounded_rectangle([bx, 94, bx + 324, 214], radius=12, fill=WHITE, outline=BLUE, width=2)
        text_center(dr, bx + 162, 134, t1, font(True, 20), NAVY)
        text_center(dr, bx + 162, 176, t2, font(False, 18), SLATE)
    for x0 in [394, 774, 1154]:
        draw_arrow(dr, (x0, 154), (x0 + 50, 154), fill=BLUE, width=5, head=13)

    # Bottom container: ID-swap causes
    dr.rounded_rectangle([36, 274, 1564, 464], radius=18, fill=RED_BG, outline=RED, width=3)
    text_center(dr, 800, 308, '（b）单视角跟踪中导致编号中断或互换（串号）的三类常见情形', font(True, 22), RED)

    causes = [
        (68, '1. 遮挡与漏检断轨', '车辆被大车挡住数帧后再现，\n原轨迹可能结束并分配新编号'),
        (574, '2. 车辆交汇与近距并排', '两车靠近或交错时预测位置重叠，\n帧间关联易把两个编号互换'),
        (1080, '3. 相机晃动与运动突变', '无人机姿态波动或车辆急拐弯，\n线性运动预测偏离真实位置'),
    ]
    for cx, t1, t2 in causes:
        dr.rounded_rectangle([cx, 338, cx + 452, 442], radius=12, fill=WHITE, outline=RED, width=2)
        text_center(dr, cx + 226, 366, t1, font(True, 20), RED)
        l1, l2 = t2.split('\n')
        text_center(dr, cx + 226, 398, l1, font(False, 17), INK)
        text_center(dr, cx + 226, 422, l2, font(False, 17), SLATE)

    im.save(OUT / 'fig2-4a_mot_tracking_loop.png', dpi=(300, 300))


def main() -> None:
    make_fig2_0_obs_coord()
    make_fig2_3b_appearance_pipeline()
    make_fig2_4a_mot_loop()
    print('Generated 3 new Chapter 2 diagrams cleanly!')


if __name__ == '__main__':
    main()
