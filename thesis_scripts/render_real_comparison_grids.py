#!/usr/bin/env python3
"""Render publication-grade real aerial RGB multi-method comparison grids
directly matching the layout of /root/rjy/实验数据展示.png:
  - Rows = methods (top baselines -> bottom Ours)
  - Columns = 4 real CAM_BOTTOM drone scenes (Cols 1-2 Griffin-25m | Cols 3-4 Griffin-40m)
  - Green boxes = correctly matched targets (TP)
  - Orange-red boxes = false matches (FP)
  - Crimson ROI highlight box at identical coordinates across all rows of a column
    marking the key region where baselines miss/mismatch and Ours succeeds.
  - Pure 8-bit RGB PNG output (zero alpha, 300 dpi).
"""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BUNDLE_DIR = Path('/root/rjy/work/real_grids_bundle')
OUT_DIR = Path('/root/rjy/thesis_v1/figures')

FONT_REG = '/tmp/thesis_fonts/ThesisSansSC-Regular.otf'
FONT_BOLD = '/tmp/thesis_fonts/ThesisSansSC-Bold.otf'

GREEN = (34, 211, 94)      # TP box
RED_FP = (255, 115, 29)    # FP box (vivid orange-red distinct from ROI frame)
ROI_RED = (220, 38, 38)    # Key difference ROI highlight box
INK = (24, 34, 48)
SLATE = (71, 85, 105)
WHITE = (255, 255, 255)


def compute_smart_crop(vis_a: dict[str, list[int]], target_w: int = 1920, target_h: int = 1080, aspect: float = 4.0 / 3.0):
    """Compute a clean 4:3 crop window inside 1920x1080 containing all visible targets with balanced padding."""
    if not vis_a:
        w = int(target_h * aspect)
        x0 = (target_w - w) // 2
        return (x0, 0, x0 + w, target_h)
    xs1 = [bb[0] for bb in vis_a.values()]
    ys1 = [bb[1] for bb in vis_a.values()]
    xs2 = [bb[2] for bb in vis_a.values()]
    ys2 = [bb[3] for bb in vis_a.values()]
    bx1, by1, bx2, by2 = min(xs1), min(ys1), max(xs2), max(ys2)
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    bw = max(bx2 - bx1, 480) * 1.28
    bh = max(by2 - by1, 360) * 1.28
    # Enforce aspect ratio
    if bw / bh > aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    # Clamp to image dimensions (max height = 1080 -> max width = 1440)
    max_h = target_h
    max_w = int(round(max_h * aspect))
    if bh > max_h:
        bh = max_h
        bw = max_w
    if bw > target_w:
        bw = target_w
        bh = bw / aspect
    x1 = int(round(cx - bw * 0.5))
    y1 = int(round(cy - bh * 0.5))
    x2 = int(round(x1 + bw))
    y2 = int(round(y1 + bh))
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > target_w:
        x1 = max(0, x1 - (x2 - target_w))
        x2 = target_w
    if y2 > target_h:
        y1 = max(0, y1 - (y2 - target_h))
        y2 = target_h
    return (x1, y1, x2, y2)


def pick_roi_box(case: dict, methods: list[str], crop_box: tuple[int, int, int, int]):
    """Find the most informative target(s) where Ours has TP while >=1 baseline misses or FPs,
    and return a compact highlight rectangle around that target cluster."""
    vis_a = {int(k): v for k, v in case['vis_a'].items()}
    ours_tp = set(case['eval']['Ours']['vis_tp'])
    baselines = [m for m in methods if m != 'Ours']
    # Score each Ours TP target by how many baselines missed it
    scored = []
    for a in ours_tp:
        if a not in vis_a:
            continue
        miss_cnt = sum(1 for m in baselines if a not in case['eval'][m]['vis_tp'])
        bb = vis_a[a]
        # Prefer targets well inside the crop and missed by most baselines
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        x1c, y1c, x2c, y2c = crop_box
        margin_ok = (x1c + 60 < cx < x2c - 60) and (y1c + 60 < cy < y2c - 60)
        scored.append((miss_cnt, int(margin_ok), (bb[2] - bb[0]) * (bb[3] - bb[1]), a))
    if not scored:
        return None
    scored.sort(reverse=True)
    # Pick top 1-2 closely located targets with max miss count
    top_miss = scored[0][0]
    anchor_a = scored[0][3]
    ab = vis_a[anchor_a]
    acx, acy = 0.5 * (ab[0] + ab[2]), 0.5 * (ab[1] + ab[3])
    cluster = [ab]
    for mc, _, _, a2 in scored[1:]:
        if mc < max(1, top_miss - 1):
            continue
        b2 = vis_a[a2]
        c2x, c2y = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
        if abs(c2x - acx) < 360 and abs(c2y - acy) < 280:
            cluster.append(b2)
            if len(cluster) >= 2:
                break
    rx1 = min(b[0] for b in cluster) - 34
    ry1 = min(b[1] for b in cluster) - 34
    rx2 = max(b[2] for b in cluster) + 34
    ry2 = max(b[3] for b in cluster) + 34
    # Enforce minimum readable ROI box size
    if rx2 - rx1 < 220:
        pad = (220 - (rx2 - rx1)) // 2
        rx1 -= pad; rx2 += pad
    if ry2 - ry1 < 180:
        pad = (180 - (ry2 - ry1)) // 2
        ry1 -= pad; ry2 += pad
    return (rx1, ry1, rx2, ry2)


def draw_dashed_rect(dr: ImageDraw.ImageDraw, bb, color, width=3, dash=8, gap=5):
    x1, y1, x2, y2 = bb
    for x in range(x1, x2, dash + gap):
        dr.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        dr.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash + gap):
        dr.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        dr.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


def render_grid(cases: list[dict], methods: list[str], group_labels: list[str], out_path: Path):
    assert len(cases) == 4, f'Expected 4 cases, got {len(cases)}'
    tile_w, tile_h = 520, 390
    left_w = 270
    gap_x = 10
    gap_group = 26
    gap_y = 10
    top_h = 62
    bot_h = 64
    right_m = 20

    total_w = left_w + 4 * tile_w + 2 * gap_x + gap_group + right_m
    total_h = top_h + len(methods) * tile_h + (len(methods) - 1) * gap_y + bot_h

    canvas = Image.new('RGB', (total_w, total_h), WHITE)
    dr = ImageDraw.Draw(canvas)

    f_lbl = ImageFont.truetype(FONT_REG, 32)
    f_lbl_bold = ImageFont.truetype(FONT_BOLD, 34)
    f_grp = ImageFont.truetype(FONT_BOLD, 30)
    f_leg = ImageFont.truetype(FONT_REG, 24)

    # Top minimal legend (centered over the 4 image columns)
    grid_x0 = left_w
    grid_x1 = total_w - right_m
    grid_cx = (grid_x0 + grid_x1) // 2
    leg_items = [
        ('solid', GREEN, '正确配对目标（TP）'),
        ('dashed', RED_FP, '错误配对目标（FP）'),
        ('roi', ROI_RED, '关键差异对比区'),
    ]
    # Measure legend total width
    lw_total = 0
    for _, _, txt in leg_items:
        lw_total += 38 + int(dr.textlength(txt, font=f_leg)) + 48
    lw_total -= 48
    lx = grid_cx - lw_total // 2
    ly = 18
    for kind, col, txt in leg_items:
        bx = (lx, ly + 4, lx + 28, ly + 24)
        if kind == 'solid':
            dr.rectangle(bx, outline=col, width=3)
        elif kind == 'dashed':
            draw_dashed_rect(dr, bx, col, width=3, dash=6, gap=3)
        else:
            dr.rectangle(bx, outline=col, width=4)
        dr.text((lx + 36, ly), txt, fill=INK, font=f_leg)
        lx += 38 + int(dr.textlength(txt, font=f_leg)) + 48

    # Column x-offsets
    col_xs = [
        left_w,
        left_w + tile_w + gap_x,
        left_w + 2 * tile_w + gap_x + gap_group,
        left_w + 3 * tile_w + 2 * gap_x + gap_group,
    ]

    # Preload base images, smart crop, and ROI per column
    col_data = []
    for c in cases:
        im = Image.open(BUNDLE_DIR / c['img']).convert('RGB')
        crop_box = compute_smart_crop(c['vis_a'])
        roi_box = pick_roi_box(c, methods, crop_box)
        col_data.append((im, crop_box, roi_box))

    for ri, m in enumerate(methods):
        ry = top_h + ri * (tile_h + gap_y)
        # Left method label (right-aligned with clean breathing space)
        font_use = f_lbl_bold if m == 'Ours' else f_lbl
        tw = dr.textlength(m, font=font_use)
        bbox_t = dr.textbbox((0, 0), m, font=font_use)
        th = bbox_t[3] - bbox_t[1]
        dr.text((left_w - 24 - tw, ry + (tile_h - th) // 2 - bbox_t[1]), m, fill=INK, font=font_use)

        for ci, (c, (base_im, crop_box, roi_box)) in enumerate(zip(cases, col_data)):
            x1c, y1c, x2c, y2c = crop_box
            cw, ch = x2c - x1c, y2c - y1c
            sx, sy = tile_w / cw, tile_h / ch

            tile = base_im.crop(crop_box).resize((tile_w, tile_h), Image.LANCZOS)
            tdr = ImageDraw.Draw(tile)
            vis_a = {int(k): v for k, v in c['vis_a'].items()}
            ev_m = c['eval'][m]

            def map_bb(bb):
                nx1 = max(2, int(round((bb[0] - x1c) * sx)))
                ny1 = max(2, int(round((bb[1] - y1c) * sy)))
                nx2 = min(tile_w - 3, int(round((bb[2] - x1c) * sx)))
                ny2 = min(tile_h - 3, int(round((bb[3] - y1c) * sy)))
                return (nx1, ny1, nx2, ny2)

            # Draw TP green boxes
            for a in ev_m['vis_tp']:
                if a in vis_a:
                    mb = map_bb(vis_a[a])
                    if mb[2] > mb[0] + 4 and mb[3] > mb[1] + 4:
                        tdr.rectangle(mb, outline=GREEN, width=3)

            # Draw FP dashed orange-red boxes
            for a in ev_m['vis_fp']:
                if a in vis_a:
                    mb = map_bb(vis_a[a])
                    if mb[2] > mb[0] + 4 and mb[3] > mb[1] + 4:
                        draw_dashed_rect(tdr, mb, RED_FP, width=3, dash=7, gap=4)

            # Draw identical red ROI highlight rectangle across all rows of this column
            if roi_box is not None:
                rmb = map_bb(roi_box)
                if rmb[2] > rmb[0] + 10 and rmb[3] > rmb[1] + 10:
                    tdr.rectangle(rmb, outline=ROI_RED, width=4)

            canvas.paste(tile, (col_xs[ci], ry))

    # Bottom group labels centered under Cols 0-1 and Cols 2-3
    by = top_h + len(methods) * tile_h + (len(methods) - 1) * gap_y + 16
    g1_cx = (col_xs[0] + col_xs[1] + tile_w) // 2
    g2_cx = (col_xs[2] + col_xs[3] + tile_w) // 2
    for gx, gtxt in [(g1_cx, group_labels[0]), (g2_cx, group_labels[1])]:
        gw = dr.textlength(gtxt, font=f_grp)
        dr.text((gx - gw / 2, by), gtxt, fill=INK, font=f_grp)

    canvas.save(out_path, format='PNG', dpi=(300, 300))
    print(f'SAVED {out_path} ({canvas.size[0]}x{canvas.size[1]}, mode={canvas.mode})')


def main():
    bundle = json.loads((BUNDLE_DIR / 'bundle.json').read_text(encoding='utf-8'))
    ch3_methods = ['Hungarian', 'Point-ICP', 'GNC-TLS', 'MAC-Clique', 'Ours']
    ch4_methods = ['单帧基线', 'RC+OC-SORT', 'RC+ByteTrack', 'RC+CoAlign', 'Ours']

    render_grid(
        bundle['ch3'], ch3_methods,
        ['Griffin-25m', 'Griffin-40m'],
        OUT_DIR / 'fig3-7_real_aerial_comparison_grid.png',
    )
    render_grid(
        bundle['ch4'], ch4_methods,
        ['Griffin-25m', 'Griffin-40m'],
        OUT_DIR / 'fig4-6_real_temporal_comparison_grid.png',
    )


if __name__ == '__main__':
    main()
