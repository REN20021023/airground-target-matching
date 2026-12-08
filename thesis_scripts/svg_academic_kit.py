#!/usr/bin/env python3
"""Refined Wu-Hao / CVPR / Nature-grade pure-Python vector SVG kit for v7.0 thesis.

100% compliant with lab-44's offline PDF vector embedder (figure_objects.py):
  - Allowed tags ONLY: <svg>, <defs>, <marker>, <g>, <rect>, <circle>, <path> (M/L/H/V/C/Z), <text> (no children)
  - Allowed transforms ONLY: translate(), scale(), rotate()
  - Allowed colors ONLY: #RRGGBB / #RGB / white / black / none (no rgba, no opacity, no gradients)
"""
from __future__ import annotations

import math
from xml.sax.saxutils import escape

# ==============================================================================
# Editorial Academic Palette (Muted Morandi / Nature / Wu-Hao NPU Style)
# ==============================================================================
C_INK      = '#1E293B'   # Primary dark slate ink
C_TEXT     = '#334155'   # Body text slate
C_MUTED    = '#64748B'   # Axis ticks & secondary annotations
C_SUBTLE   = '#94A3B8'   # Muted dashes & minor lines
C_BORDER   = '#CBD5E1'   # Subtle neutral border
C_GRID     = '#E6ECF2'   # Very soft chart gridline
C_SHADOW   = '#E8EEF5'   # Subtle 2px card drop shadow
C_PANEL    = '#F8FAFC'   # Airy neutral tint
C_BG       = '#FFFFFF'   # Pure white canvas

# Semantic Editorial Accents (with harmonious soft tints & delicate borders)
C_BLUE     = '#3B6E9C'   # Ground / Spatial / Primary Steel Blue
C_BLUE_BG  = '#EEF5FB'
C_BLUE_BD  = '#A9C6DF'

C_TEAL     = '#2B8A7E'   # Aerial / Temporal / Sage Teal
C_TEAL_BG  = '#ECF7F5'
C_TEAL_BD  = '#9AD0C8'

C_RED      = '#C84B3C'   # Ours / Highlight / Budget Redline (Terracotta)
C_RED_BG   = '#FDF2F0'
C_RED_BD   = '#E6B4AD'

C_AMBER    = '#C7862E'   # Drift / Warning / Ochre
C_AMBER_BG = '#FCF6EB'
C_AMBER_BD = '#E2C69A'

C_PURPLE   = '#7560A8'   # Macro Pose / GNC / Soft Lavender
C_PURPLE_BG= '#F5F2FA'
C_PURPLE_BD= '#C5B9DF'

C_GREEN    = '#3E8454'   # TP / Safe Gate Pass / Muted Forest
C_GREEN_BG = '#EFF7F1'
C_GREEN_BD = '#A6CEB2'

C_BROWN    = '#8C6248'   # RANSAC / Secondary warm earth
C_ROSE     = '#B55078'   # ByteTrack / RRWM muted rose
C_ROAD     = '#EDF1F5'   # Road asphalt tint
C_BLDG     = '#DCE4EC'   # Building block fill
C_BLDG_BD  = '#9FB1C3'   # Building block stroke


def esc(s: str) -> str:
    return escape(str(s), {'"': '&quot;', "'": '&apos;'})


def svg_wrap(w: int, h: int, body: str, defs: str = '') -> str:
    d_block = f'<defs>\n{defs}\n</defs>\n' if defs else ''
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'{d_block}'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{C_BG}" stroke="none"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def arrow_marker(mid: str, color: str, size: float = 5.5) -> str:
    return (
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.2" refY="5" '
        f'markerWidth="{size}" markerHeight="{size}" orient="auto">'
        f'<path d="M 0 1.2 L 9.5 5 L 0 8.8 L 2.2 5 Z" fill="{color}" stroke="none"/>'
        f'</marker>'
    )


def rect(x, y, w, h, fill=C_BG, stroke='none', sw=1.1, rx=0, dash=None) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ''
    rxa = f' rx="{rx}" ry="{rx}"' if rx else ''
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"{rxa} fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


def shadow_rect(x, y, w, h, fill=C_BG, stroke=C_BORDER, sw=1.0, rx=6, dx=2.0, dy=2.0) -> str:
    return rect(x + dx, y + dy, w, h, fill=C_SHADOW, stroke='none', rx=rx) + '\n' + rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx)


def line(x1, y1, x2, y2, stroke=C_TEXT, sw=1.3, dash=None, marker_end=None, cap='round') -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ''
    me = f' marker-end="url(#{marker_end})"' if marker_end else ''
    return f'<path d="M {x1:.2f} {y1:.2f} L {x2:.2f} {y2:.2f}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}"{da}{me}/>'


def curve(x1, y1, cx1, cy1, cx2, cy2, x2, y2, stroke=C_TEXT, sw=1.4, dash=None, marker_end=None) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ''
    me = f' marker-end="url(#{marker_end})"' if marker_end else ''
    return f'<path d="M {x1:.2f} {y1:.2f} C {cx1:.2f} {cy1:.2f} {cx2:.2f} {cy2:.2f} {x2:.2f} {y2:.2f}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}{me}/>'


def poly_path(pts: list[tuple[float, float]], stroke=C_BLUE, sw=2.0, fill='none', dash=None, close=False, marker_end=None) -> str:
    if not pts:
        return ''
    segs = [f'M {pts[0][0]:.2f} {pts[0][1]:.2f}'] + [f'L {x:.2f} {y:.2f}' for x, y in pts[1:]]
    if close:
        segs.append('Z')
    da = f' stroke-dasharray="{dash}"' if dash else ''
    me = f' marker-end="url(#{marker_end})"' if marker_end else ''
    return f'<path d="{" ".join(segs)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}{me}/>'


def circle(cx, cy, r, fill=C_BLUE, stroke='none', sw=1.0, dash=None) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


def text(x, y, s: str, size=11.0, fill=C_TEXT, anchor='start', bold=False) -> str:
    fw = ' font-weight="bold"' if bold else ''
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{fw}>{esc(s)}</text>'


def pill(x, y, w, h, label: str, fill=C_BLUE_BG, stroke=C_BLUE_BD, tcol=C_BLUE, size=9.5, bold=True) -> str:
    return '\n'.join([
        rect(x, y, w, h, fill=fill, stroke=stroke, sw=0.9, rx=h / 2),
        text(x + w / 2, y + h / 2 + size * 0.35, label, size=size, fill=tcol, anchor='middle', bold=bold),
    ])


def box_lines(x, y, w, h, lines: list[str], fill=C_BG, stroke=C_BLUE_BD, title_color=C_INK, text_color=C_TEXT,
              rx=6, title_size=11.2, body_size=9.6, sw=1.1, shadow=False) -> str:
    out = [shadow_rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx) if shadow else rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx)]
    n = len(lines)
    if n == 0:
        return out[0]
    line_h = body_size + 5.2
    total_h = title_size + (n - 1) * line_h
    start_y = y + (h - total_h) / 2 + title_size * 0.80
    out.append(text(x + w / 2, start_y, lines[0], size=title_size, fill=title_color, anchor='middle', bold=True))
    for idx, ln in enumerate(lines[1:], start=1):
        out.append(text(x + w / 2, start_y + idx * line_h, ln, size=body_size, fill=text_color, anchor='middle'))
    return '\n'.join(out)


def stage_container(x, y, w, h, num: str, title: str, bg=C_BLUE_BG, border=C_BLUE_BD, accent=C_BLUE) -> str:
    """Wu-Hao editorial numbered stage box (soft pastel fill, clean numbered header)."""
    return '\n'.join([
        rect(x, y, w, h, fill=bg, stroke=border, sw=1.2, rx=7),
        rect(x + 10, y + 8, 22, 16, fill=accent, stroke='none', rx=4),
        text(x + 21, y + 19.8, num, size=9.4, fill=C_BG, anchor='middle', bold=True),
        text(x + 40, y + 20.2, title, size=11.2, fill=accent, bold=True),
    ])


def open_axes(x, y, w, h, yticks: list[tuple[float, str]], ymin: float, ymax: float,
              ylabel: str = '', x_axis=True, y_axis=True, grid=True) -> str:
    """Publication-grade open-spine chart axes (bottom + left spines only, subtle dashed horizontal grid)."""
    out = []
    if grid:
        for yv, _ in yticks:
            yy = y + h - (yv - ymin) / (ymax - ymin) * h
            if abs(yv - ymin) > 1e-6:
                out.append(line(x, yy, x + w, yy, stroke=C_GRID, sw=0.85, dash='3 3'))
    if y_axis:
        out.append(line(x, y, x, y + h, stroke=C_TEXT, sw=1.15, cap='square'))
        for yv, ylb in yticks:
            yy = y + h - (yv - ymin) / (ymax - ymin) * h
            out.append(line(x - 4, yy, x, yy, stroke=C_TEXT, sw=1.0, cap='butt'))
            out.append(text(x - 7, yy + 3.5, ylb, size=9.4, fill=C_MUTED, anchor='end'))
    if x_axis:
        out.append(line(x, y + h, x + w, y + h, stroke=C_TEXT, sw=1.15, cap='square'))
    if ylabel:
        out.append(text(x - 6, y - 9, ylabel, size=9.4, fill=C_MUTED, anchor='end'))
    return '\n'.join(out)


def car_icon(cx, cy, deg=0.0, fill=C_BLUE, stroke=C_INK, w=24.0, h=12.0, dashed=False, label='') -> str:
    """Crisp top-down vector vehicle silhouette (facing +x at deg=0)."""
    da = ' stroke-dasharray="3 2"' if dashed else ''
    hw, hh = w / 2.0, h / 2.0
    parts = [f'<g transform="translate({cx:.2f},{cy:.2f}) rotate({deg:.1f})">']
    parts.append(f'<rect x="{-hw:.2f}" y="{-hh:.2f}" width="{w:.2f}" height="{h:.2f}" rx="3.2" ry="3.2" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{da}/>')
    if not dashed:
        # Front windshield & cabin roof
        parts.append(f'<rect x="{-hw*0.35:.2f}" y="{-hh*0.72:.2f}" width="{w*0.50:.2f}" height="{h*0.72:.2f}" rx="1.6" ry="1.6" fill="{C_BG}" stroke="{stroke}" stroke-width="0.6"/>')
        # Front bumper accent
        parts.append(f'<path d="M {hw-2.0:.2f} {-hh*0.65:.2f} L {hw-2.0:.2f} {hh*0.65:.2f}" fill="none" stroke="{C_BG}" stroke-width="1.2"/>')
    parts.append('</g>')
    if label:
        parts.append(text(cx, cy - hh - 4.5, label, size=8.6, fill=stroke, anchor='middle', bold=True))
    return '\n'.join(parts)


def truck_icon(cx, cy, deg=0.0, fill='#B8C4D0', stroke='#475569', w=44.0, h=17.0) -> str:
    """Top-down large freight truck obstacle for occlusion illustration."""
    hw, hh = w / 2.0, h / 2.0
    parts = [f'<g transform="translate({cx:.2f},{cy:.2f}) rotate({deg:.1f})">']
    # Trailer body
    parts.append(f'<rect x="{-hw:.2f}" y="{-hh:.2f}" width="{w*0.74:.2f}" height="{h:.2f}" rx="2.2" ry="2.2" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
    # Cab
    parts.append(f'<rect x="{-hw + w*0.76:.2f}" y="{-hh*0.92:.2f}" width="{w*0.24:.2f}" height="{h*0.92:.2f}" rx="2.0" ry="2.0" fill="#94A3B8" stroke="{stroke}" stroke-width="1.2"/>')
    parts.append('</g>')
    return '\n'.join(parts)


def uav_icon(cx, cy, scale=1.0, stroke=C_TEAL, fill=C_TEAL_BG) -> str:
    """Sleek top-down quadcopter UAV vector icon."""
    s = scale
    parts = [f'<g transform="translate({cx:.2f},{cy:.2f}) scale({s:.2f})">']
    # Diagonal arms
    parts.append(f'<path d="M -14 -14 L 14 14 M -14 14 L 14 -14" fill="none" stroke="{stroke}" stroke-width="2.6" stroke-linecap="round"/>')
    # Four rotor guards + hub
    for rx, ry in [(-14, -14), (14, -14), (-14, 14), (14, 14)]:
        parts.append(f'<circle cx="{rx}" cy="{ry}" r="7.5" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        parts.append(f'<circle cx="{rx}" cy="{ry}" r="2.2" fill="{stroke}" stroke="none"/>')
    # Central body + gimbal
    parts.append(f'<rect x="-7" y="-5" width="14" height="10" rx="3" ry="3" fill="{stroke}" stroke="{C_BG}" stroke-width="1.0"/>')
    parts.append(f'<circle cx="0" cy="0" r="2.6" fill="{C_BG}" stroke="none"/>')
    parts.append('</g>')
    return '\n'.join(parts)
