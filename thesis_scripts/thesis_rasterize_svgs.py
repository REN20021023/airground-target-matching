#!/usr/bin/env python3
"""Clean pure-Python 2.5x rasterizer for the 6 simple vector SVGs in draft_v20 (for Word DOCX embedding)."""
from __future__ import annotations

import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = '/tmp/thesis_fonts/ThesisSansSC-Bold.otf'
FONT_REG = '/tmp/thesis_fonts/ThesisSansSC-Regular.otf'


def parse_color(val: str | None, opacity: float = 1.0):
    if not val or val in ('none', 'transparent'):
        return None
    val = val.strip()
    if val.startswith('#'):
        h = val[1:]
        if len(h) == 3:
            r, g, b = int(h[0]*2, 16), int(h[1]*2, 16), int(h[2]*2, 16)
        else:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (r, g, b, int(round(255 * opacity)))
    m = re.match(r'rgba?\(([^)]+)\)', val)
    if m:
        parts = [float(x.strip()) for x in m.group(1).split(',')]
        a = parts[3] if len(parts) > 3 else 1.0
        return (int(parts[0]), int(parts[1]), int(parts[2]), int(round(255 * a * opacity)))
    named = {'white': (255, 255, 255), 'black': (0, 0, 0), 'red': (220, 38, 38), 'blue': (37, 99, 235), 'gray': (100, 116, 139)}
    if val.lower() in named:
        r, g, b = named[val.lower()]
        return (r, g, b, int(round(255 * opacity)))
    return (30, 41, 59, int(round(255 * opacity)))


def parse_path_pts(d: str):
    tokens = re.findall(r'[MLHVQCZmlhvqcz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', d)
    pts = []
    subpaths = []
    cmd = None
    i = 0
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    while i < len(tokens):
        t = tokens[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in ('Z', 'z'):
                if pts:
                    pts.append((sx, sy))
                    subpaths.append((pts, True))
                    pts = []
                continue
        if cmd in ('M', 'm'):
            if pts:
                subpaths.append((pts, False))
                pts = []
            x, y = float(tokens[i]), float(tokens[i+1]); i += 2
            if cmd == 'm':
                x, y = cx + x, cy + y
            cx, cy = x, y
            sx, sy = x, y
            pts.append((cx, cy))
            cmd = 'L' if cmd == 'M' else 'l'
        elif cmd in ('L', 'l'):
            x, y = float(tokens[i]), float(tokens[i+1]); i += 2
            if cmd == 'l':
                x, y = cx + x, cy + y
            cx, cy = x, y
            pts.append((cx, cy))
        elif cmd in ('H', 'h'):
            x = float(tokens[i]); i += 1
            cx = cx + x if cmd == 'h' else x
            pts.append((cx, cy))
        elif cmd in ('V', 'v'):
            y = float(tokens[i]); i += 1
            cy = cy + y if cmd == 'v' else y
            pts.append((cx, cy))
        elif cmd in ('Q', 'q'):
            x1, y1, x2, y2 = [float(tokens[i+k]) for k in range(4)]; i += 4
            if cmd == 'q':
                x1, y1, x2, y2 = cx+x1, cy+y1, cx+x2, cy+y2
            x0, y0 = cx, cy
            for s in range(1, 13):
                u = s / 12.0
                px = (1-u)**2 * x0 + 2*(1-u)*u * x1 + u**2 * x2
                py = (1-u)**2 * y0 + 2*(1-u)*u * y1 + u**2 * y2
                pts.append((px, py))
            cx, cy = x2, y2
        elif cmd in ('C', 'c'):
            x1, y1, x2, y2, x3, y3 = [float(tokens[i+k]) for k in range(6)]; i += 6
            if cmd == 'c':
                x1, y1, x2, y2, x3, y3 = cx+x1, cy+y1, cx+x2, cy+y2, cx+x3, cy+y3
            x0, y0 = cx, cy
            for s in range(1, 17):
                u = s / 16.0
                px = (1-u)**3*x0 + 3*(1-u)**2*u*x1 + 3*(1-u)*u**2*x2 + u**3*x3
                py = (1-u)**3*y0 + 3*(1-u)**2*u*y1 + 3*(1-u)*u**2*y2 + u**3*y3
                pts.append((px, py))
            cx, cy = x3, y3
        else:
            i += 1
    if pts:
        subpaths.append((pts, False))
    return subpaths


def draw_dashed(dr: ImageDraw.ImageDraw, pts, color, width, dash=(10, 7)):
    on, off = dash
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + on, dist)
            dr.line([(a[0] + ux*pos, a[1] + uy*pos), (a[0] + ux*end, a[1] + uy*end)], fill=color, width=width)
            pos += on + off


def render_svg(svg_path: Path, out_png: Path, scale: float = 2.5) -> None:
    root = ET.parse(svg_path).getroot()
    vb = root.attrib.get('viewBox', '0 0 740 320').split()
    vx, vy, vw, vh = [float(x) for x in vb]
    W, H = int(round(vw * scale)), int(round(vh * scale))
    im = Image.new('RGBA', (W, H), (255, 255, 255, 255))
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    def tf(x, y, ox, oy):
        return ((x + ox - vx) * scale, (y + oy - vy) * scale)

    def walk(el, ox=0.0, oy=0.0, g_op=1.0):
        tag = el.tag.split('}')[-1]
        if tag in ('defs', 'marker', 'title', 'desc'):
            return
        tr = el.attrib.get('transform', '')
        dx, dy = 0.0, 0.0
        m = re.search(r'translate\(([-+]?\d*\.?\d+)(?:[,\s]+([-+]?\d*\.?\d+))?\)', tr)
        if m:
            dx = float(m.group(1))
            dy = float(m.group(2)) if m.group(2) else 0.0
        op = g_op * float(el.attrib.get('opacity', '1'))
        fill_op = op * float(el.attrib.get('fill-opacity', '1'))
        stroke_op = op * float(el.attrib.get('stroke-opacity', '1'))
        fill = parse_color(el.attrib.get('fill'), fill_op)
        stroke = parse_color(el.attrib.get('stroke'), stroke_op)
        sw = max(1, int(round(float(el.attrib.get('stroke-width', '1')) * scale)))
        dash_attr = el.attrib.get('stroke-dasharray')

        if tag == 'rect':
            x = float(el.attrib.get('x', '0'))
            y = float(el.attrib.get('y', '0'))
            w = float(el.attrib.get('width', '0'))
            h = float(el.attrib.get('height', '0'))
            rx = float(el.attrib.get('rx', '0')) * scale
            p1 = tf(x, y, ox + dx, oy + dy)
            p2 = tf(x + w, y + h, ox + dx, oy + dy)
            if rx > 0.5:
                dr.rounded_rectangle([p1[0], p1[1], p2[0], p2[1]], radius=rx, fill=fill, outline=stroke, width=sw if stroke else 0)
            else:
                dr.rectangle([p1[0], p1[1], p2[0], p2[1]], fill=fill, outline=stroke, width=sw if stroke else 0)
        elif tag == 'circle':
            cx = float(el.attrib.get('cx', '0'))
            cy = float(el.attrib.get('cy', '0'))
            r = float(el.attrib.get('r', '0')) * scale
            p = tf(cx, cy, ox + dx, oy + dy)
            dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=fill, outline=stroke, width=sw if stroke else 0)
        elif tag == 'path':
            d = el.attrib.get('d', '')
            for pts, closed in parse_path_pts(d):
                tpts = [tf(px, py, ox + dx, oy + dy) for px, py in pts]
                if len(tpts) >= 3 and fill is not None:
                    dr.polygon(tpts, fill=fill)
                if len(tpts) >= 2 and stroke is not None:
                    if dash_attr:
                        nums = [float(x) * scale for x in re.findall(r'[\d.]+', dash_attr)]
                        dash = (nums[0], nums[1] if len(nums) > 1 else nums[0]) if nums else (10, 6)
                        draw_dashed(dr, tpts, stroke, sw, dash=dash)
                    else:
                        dr.line(tpts, fill=stroke, width=sw, joint='curve')
                if el.attrib.get('marker-end') and len(tpts) >= 2 and stroke is not None:
                    p_end, p_prev = tpts[-1], tpts[-2]
                    ang = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
                    alen = 7.5 * scale
                    aw = 4.2 * scale
                    p1 = (p_end[0] - alen * math.cos(ang) + aw * math.sin(ang), p_end[1] - alen * math.sin(ang) - aw * math.cos(ang))
                    p2 = (p_end[0] - alen * math.cos(ang) - aw * math.sin(ang), p_end[1] - alen * math.sin(ang) + aw * math.cos(ang))
                    dr.polygon([p_end, p1, p2], fill=stroke)
        elif tag == 'text':
            txt = ''.join(el.itertext()).strip()
            if txt:
                x = float(el.attrib.get('x', '0'))
                y = float(el.attrib.get('y', '0'))
                fs = float(re.sub(r'px$', '', el.attrib.get('font-size', '12'))) * scale * 0.85
                fw = el.attrib.get('font-weight', 'normal')
                bold = fw in ('bold', '700', '800', '900')
                font = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, max(10, int(round(fs))))
                anchor = el.attrib.get('text-anchor', 'start')
                p = tf(x, y, ox + dx, oy + dy)
                bb = dr.textbbox((0, 0), txt, font=font)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = p[0] - tw / 2 if anchor == 'middle' else (p[0] - tw if anchor == 'end' else p[0])
                ty = p[1] - th * 0.95 - bb[1]
                col = fill or (30, 41, 59, 255)
                dr.text((tx, ty), txt, font=font, fill=col)

        for child in el:
            walk(child, ox + dx, oy + dy, op)

    walk(root)
    merged = Image.alpha_composite(im, ov).convert('RGB')
    merged.save(out_png, format='PNG')


def main() -> None:
    src = Path('/root/rjy/thesis_v1/figures')
    out = Path('/tmp/thesis_svg_pngs')
    out.mkdir(parents=True, exist_ok=True)
    for svg in sorted(src.glob('*.svg')):
        dst = out / (svg.stem + '.png')
        render_svg(svg, dst, scale=2.5)
        print('OK:', dst.name, Image.open(dst).size)


if __name__ == '__main__':
    main()
