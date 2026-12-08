#!/usr/bin/env python3
"""Compile v20.0 NPU A4 Duplex Master's Thesis PDFs (Official NPU Version + Double-Blind Anonymized Version).

Strictly aligned with Zou Jiaxiang's 2026 NPU Software Engineering Master's Thesis template
and v16->v20 Final Revision Guide:
  1. Official NPU Outer Cover, Chinese Inner Title Page, English Title Page (Master of Software Engineering),
     and Committee Table Page (with authentic full-blind reviewer rows & defense committee table).
  2. Roman front-matter: 摘 要 (1-page compact ~920 zh chars) -> Abstract -> 目 录 (including 摘 要, Abstract,
     目 录, Ch1-Ch6, 参考文献, 附 录 + 附录 A/B, 致 谢, 在学期间发表的学术成果和参加科研情况; no Appendix H3 clutter).
  3. Authentic NPU typography: 16 pt H1 centered SimHei, 14 pt H2 left SimHei, 12 pt H3 left SimHei,
     12 pt body SimSun/TNR, 10.5 pt captions/tables/refs, 9 pt odd-chapter / even-university headers.
  4. Automatic right-aligned numbered display equations: (2-1), (3-1), (4-1), (A-1), (B-1).
  5. Formal Algorithm Blocks (算法 3-1, 算法 4-1) and FIXED smart non-wrapping table renderer:
     - ALWAYS parses cell markup via richlines() so **bold** renders in true bold weight (ZERO literal **).
     - Measures bold tokens using font 'B' + numeric safety buffer so decimal numbers NEVER wrap mid-number.
     - True L/C/R column alignment and orphan 1-row continuation protection.
  6. Official NPU Intellectual Property & Originality Declaration final recto page (official PDF only).
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, '/root/rjy/tools/thesis_review')
import render_book as rb  # noqa: E402

sample = rb.sample
core = rb.core
W, H, LEFT, RIGHT, TOP, BOTTOM, BODY = (
    rb.W, rb.H, rb.LEFT, rb.RIGHT, rb.TOP, rb.BOTTOM, rb.BODY
)

CAPTION_V20 = re.compile(r'\*\*(((?:图|表|算法)\s*[1-6AB]-[0-9]+)　.+)\*\*')
ASCII_TOKEN = re.compile(r'[A-Za-z0-9+−\-][A-Za-z0-9_,+.\-−±*/°%]*')
REF_ID = r'(?:[1-6AB]-[1-9]\d*)'
SECTION_ID = r'(?:[1-6]\.[1-9](?:\.[1-9])?)'
HAS_MARKUP = re.compile(r'\*\*|`|\\\(')


def norm_label(lbl: str) -> str:
    return re.sub(r'\s+', '', lbl)


def blocks_from_v20(source: list[str]) -> list[rb.Block]:
    """Parse v20 Markdown starting at line 5 (## 摘 要), recognizing figures, tables & algorithms."""
    result = []
    i = 5
    while i < len(source):
        s = source[i]
        if not s.strip():
            i += 1
            continue
        a = i
        if m := rb.HEADING.fullmatch(s):
            block = rb.Block('heading', i, i, m[2], level=len(m[1]))
        elif s == r'\[':
            i = source.index(r'\]', i + 1)
            if r'\[' in source[a + 1:i] or i == a + 1:
                raise ValueError(f'bad display at line {a}')
            block = rb.Block('display', a, i, '\n'.join(source[a + 1:i]))
        elif m := rb.FIGURE.fullmatch(s):
            i += 1
            while not source[i].strip():
                i += 1
            cap = CAPTION_V20.fullmatch(source[i])
            if not cap or not norm_label(cap[2]).startswith('图'):
                raise ValueError(f'missing figure caption at line {i}: {source[i]!r}')
            block = rb.Block('figure', a, i, cap[1], label=norm_label(cap[2]), path=m[2], alt=m[1])
        elif cap := CAPTION_V20.fullmatch(s):
            lbl = norm_label(cap[2])
            is_alg = lbl.startswith('算法')
            if not (lbl.startswith('表') or is_alg):
                raise ValueError(f'unexpected caption at line {i}: {s!r}')
            i += 1
            while not source[i].strip():
                i += 1
            rows = []
            while i < len(source) and source[i].startswith('|'):
                rows.append(tuple(core.cells(source[i])))
                i += 1
            i -= 1
            assert len(rows) >= 3
            block = rb.Block('algorithm' if is_alg else 'table', a, i, cap[1], label=lbl, rows=tuple(rows))
        else:
            block = rb.Block('prose', i, i, s)
        result.append(block)
        i += 1
    return result


def resolve_references_v20(blocks: list[rb.Block], anchors: dict) -> dict:
    """Strict cross-reference resolver supporting Zou Jiaxiang spaced & unspaced labels."""
    headings = [b.text for b in blocks if b.kind == 'heading']
    names = {norm_label(k) for k in anchors}
    names.update(anchors)
    for t in headings:
        if m := re.match(fr'({SECTION_ID})\s+', t):
            names.add(m[1])
        if m := re.match(r'第\s*([1-6])\s*章', t):
            names.add(f'第{m[1]}章')
        if m := re.match(r'附录\s*([AB])', t):
            names.add(f'附录{m[1]}')
    for b in blocks:
        if b.kind in ('prose', 'heading'):
            for m in re.finditer(r'(命题|推论)\s*([1-6AB]-\d+)', b.text):
                names.add(f'{m[1]}{m[2]}')

    checked, missed = {}, []

    def add(category, keys, line):
        checked[category] = checked.get(category, 0) + len(keys)
        for key in keys:
            if norm_label(key) not in names:
                missed.append({'source_line': line, 'target': key})

    in_bibliography = False
    max_ref = 0
    for b in blocks:
        if b.kind == 'heading' and b.level == 1:
            in_bibliography = b.text == '参考文献'
        if in_bibliography and b.kind == 'prose':
            if m := re.match(r'^\[(\d+)\]', b.text):
                max_ref = max(max_ref, int(m[1]))
    for r in range(1, max_ref + 1):
        names.add(f'[{r}]')

    in_bibliography = False
    for b in blocks:
        if b.kind == 'heading' and b.level == 1:
            in_bibliography = b.text == '参考文献'
        if b.kind not in ('prose', 'table') or in_bibliography:
            continue
        value = b.text if b.kind == 'prose' else ' '.join(cell for row in b.rows for cell in row)
        s = rb.visible(value)
        for m in re.finditer(fr'(图|表|算法)\s*({REF_ID})(?:[—至](?:图|表|算法)?\s*({REF_ID}))?', s):
            add('figures_and_tables', [m[1] + key for key in m.groups()[1:] if key], b.start)
        for m in re.finditer(fr'第\s*({SECTION_ID})(?:[—至](?:第)?\s*({SECTION_ID}))?\s*节', s):
            add('sections', [key for key in m.groups() if key], b.start)
        add('chapters_and_appendices', [norm_label(x) for x in re.findall(r'第\s*[1-6]\s*章|附录\s*[AB]', s)], b.start)
        add('results', [norm_label(x) for x in re.findall(r'(?:命题|推论)\s*[1-6AB]-\d+', s)], b.start)
        for group in re.findall(r'\[((?:[1-9]\d*)(?:[,，、–—-]\s*[1-9]\d*)*)\]', s):
            ids = []
            for piece in re.split(r'[,，、]\s*', group):
                limits = [int(x.strip()) for x in re.split(r'[–—-]', piece)]
                ids.extend(limits if len(limits) == 1 else range(limits[0], limits[1] + 1))
            add('citations', [f'[{k}]' for k in ids], b.start)
    return {'checked': checked, 'unresolved': missed}


class NPUZouThesisBook(rb.ReviewBook):
    """NPU thesis book layout strictly modeled on Zou Jiaxiang's 2026 NPU SE Master's thesis."""

    def __init__(self, school: str, *, blind: bool = False):
        super().__init__(school)
        self.blind = blind
        self.eq_chapter = ''
        self.eq_count = 0

    def section(self, title, level, front=False):
        if level == 1 and not front:
            if m := re.match(r'^第\s*(\d+)\s*章', title):
                self.eq_chapter = m.group(1)
                self.eq_count = 0
            else:
                self.eq_chapter = ''
                self.eq_count = 0
        elif level == 2 and not front:
            if m := re.match(r'^附录\s*([A-Z])', title):
                self.eq_chapter = m.group(1)
                self.eq_count = 0
        size = 16.0 if level == 1 or front else 14.0 if level == 2 else 12.0
        lines, height = sample.line_plan(self.m.richlines(title, size, BODY, font='B'), size + 5.5)
        if not front and level == 1:
            self.open_recto(title, '正文')
            self.y = 100
        min_after = 128 if (not front and level == 2) else 68 if (not front and level == 3) else 34
        self.room(height + min_after)
        start = self.anchor(title)
        self.draw_lines(lines, center=(level == 1 or front))
        self.y += height + (20 if level == 1 or front else 8)
        return start

    def display(self, block):
        eq_num_str = ''
        if self.eq_chapter:
            self.eq_count += 1
            eq_num_str = f'({self.eq_chapter}-{self.eq_count})'
        avail = BODY - (48 if eq_num_str else 1.5)
        lines, height = sample.line_plan(self.m.display(block.text, 11.8, avail), 21, 4)
        self.room(height + 16)
        self.y += 4
        start = self.anchor()
        center_x = LEFT + avail / 2 if eq_num_str else W / 2
        for b, offset in lines:
            self.place(b, center_x - b.w / 2, self.y + offset)
        if eq_num_str:
            mid_y = self.y + height * 0.56
            self.text(eq_num_str, RIGHT, mid_y, 11.2, 'S', 'right')
        self.y += height + 11
        self.report['displays'].append({
            'source': [block.start, block.end],
            'page': self.page.number,
            'top_pt': round(start.top, 2),
            'boxes': len(lines),
            'eq_num': eq_num_str,
            'max_width_pt': round(max(b.w for b, _ in lines), 2),
        })
        return start

    def column_widths_smart(self, header, cells, aligns, size, pad, single_line):
        minimum, weights = [], []
        for title, col, al in zip(header, zip(*cells), aligns):
            widths, math_width, token_floor = [], 0.0, 0.0
            for j, c in enumerate((title, *col)):
                is_bold = (j == 0) or ('**' in c)
                font_k = 'B' if is_bold else 'S'
                proxy = core.MARKUP.sub(lambda m: 'MM' if m[1] else m[2] or m[3] or '', c)
                w_val = self.m.fonts[font_k].width(proxy, size)
                if is_bold and j > 0:
                    w_val += 1.6
                widths.append(w_val)
                math_width = max(math_width, *(self.m.math(m[1], size).w for m in core.MARKUP.finditer(c) if m[1]), 0.0)
                if c in single_line:
                    token_floor = max(token_floor, w_val + 1.5)
                clean_c = re.sub(r'\\\(.+?\\\)', '', c).replace('**', '').replace('`', '')
                for tok in ASCII_TOKEN.findall(clean_c):
                    if len(tok) <= 20:
                        tw = self.m.fonts[font_k].width(tok, size)
                        if any(ch.isdigit() for ch in tok):
                            tw += 2.0
                        token_floor = max(token_floor, tw)
            body_max = max(widths[1:]) if len(widths) > 1 else 22.0
            if al == 'R':
                floor = max(body_max + 1.2, token_floor)
            elif al == 'C' and body_max <= 96.0:
                floor = max(body_max + 1.2, token_floor)
            else:
                floor = max(22.0, min(max(widths), 58.0), math_width + 0.5, token_floor)
            minimum.append(floor + 2 * pad + 0.25)
            ranked = sorted(widths)
            weights.append(max(2.0, min(245.0, ranked[(len(ranked) - 1) * 3 // 4]) - floor))
        free = BODY - sum(minimum)
        if free < 0:
            return None
        return [m + free * w / sum(weights) for m, w in zip(minimum, weights)]

    def table_block(self, block):
        label = block.label
        is_alg = (block.kind == 'algorithm')
        header, alignment, *cells = block.rows
        has_group_hdr = (not is_alg) and any('::' in h for h in header)
        if has_group_hdr:
            hdr_groups = [h.split('::', 1)[0].strip() if '::' in h else None for h in header]
            hdr_subs = [h.split('::', 1)[1].strip() if '::' in h else h.strip() for h in header]
        else:
            hdr_groups = [None] * len(header)
            hdr_subs = list(header)

        def is_cat_row(r):
            return (not is_alg) and len(r) >= 3 and bool(r[0].strip()) and all(not c.strip() for c in r[1:])

        data_only_cells = [r for r in cells if not is_cat_row(r)] or cells
        aligns = []
        for symbol, col in zip(alignment, zip(*data_only_cells)):
            if is_alg:
                aligns.append('L')
            elif symbol.startswith(':') and symbol.endswith(':'):
                aligns.append('C')
            elif symbol.endswith(':') or all(rb.NUMBER.fullmatch(c.replace('**', '').strip()) for c in col if c.strip()):
                aligns.append('R')
            else:
                aligns.append('L')
        single_line = rb.SINGLE_LINE_CELLS.get(label, ())

        chosen = None
        for size, pad in ((10.0, 4.2), (9.4, 3.6), (8.9, 3.1), (8.4, 2.7), (7.9, 2.3), (7.4, 2.0)):
            if is_alg:
                widths = [54.0, BODY - 54.0]
                chosen = (size, pad, widths)
                break
            widths = self.column_widths_smart(hdr_subs, data_only_cells, aligns, size, pad, single_line)
            if widths is not None:
                chosen = (size, pad, widths)
                break
        if chosen is None:
            size, pad = 8.4, 2.6
            right_bool = [a == 'R' for a in aligns]
            widths = self.column_widths(hdr_subs, data_only_cells, right_bool, size, pad, single_line)
        else:
            size, pad, widths = chosen

        ypad, tail = 3.6, 12.0

        def plan(row_cells, is_head):
            if (not is_head) and is_cat_row(row_cells):
                cat_txt = row_cells[0].strip().replace('**', '')
                lines = self.m.richlines(cat_txt, size, BODY - 8.0, font='S')
                lp = sample.line_plan(lines, size + 3.5, 2.3)
                return ('__CAT__', lp), lp[1] + 2 * (ypad - 0.5)
            plans = []
            font = 'B' if is_head else 'S'
            for c, w, al in zip(row_cells, widths, aligns):
                inner = max(8.0, w - 2 * pad)
                has_mk = bool(HAS_MARKUP.search(c))
                if (not has_mk) and ((al in ('R', 'C') and not is_head) or c in single_line):
                    item = self.m.text(c, size, font)
                    lines = [item] if item.w <= inner + 1e-6 else self.m.richlines(c, size, inner, font=font)
                else:
                    # ALWAYS parse **bold**, `code`, and \(math\) via richlines() — ZERO literal **!
                    lines = self.m.richlines(c, size, inner, font=font)
                plans.append(sample.line_plan(lines, size + 3.5, 2.3))
            return plans, max(h for _, h in plans) + 2 * ypad

        def plan_grouped_header():
            # Group spans: list of (start_col, end_col_excl, group_title_or_None)
            spans = []
            ci = 0
            while ci < len(hdr_groups):
                g = hdr_groups[ci]
                cj = ci + 1
                if g is not None:
                    while cj < len(hdr_groups) and hdr_groups[cj] == g:
                        cj += 1
                spans.append((ci, cj, g))
                ci = cj
            top_plans = []
            for c0, c1, g in spans:
                span_w = sum(widths[c0:c1])
                if g is not None:
                    lines = self.m.richlines(g, size, max(12.0, span_w - 2 * pad), font='B')
                    top_plans.append((c0, c1, g, sample.line_plan(lines, size + 3.2, 2.0)))
                else:
                    lines = self.m.richlines(hdr_subs[c0], size, max(12.0, span_w - 2 * pad), font='B')
                    top_plans.append((c0, c1, None, sample.line_plan(lines, size + 3.2, 2.0)))
            top_h = max((lp[1] for _, _, g, lp in top_plans if g is not None), default=size + 3.5) + 2 * 3.0
            sub_plans = []
            for ci, (sub_t, w) in enumerate(zip(hdr_subs, widths)):
                if hdr_groups[ci] is not None:
                    lines = self.m.richlines(sub_t, size, max(8.0, w - 2 * pad), font='B')
                    sub_plans.append(sample.line_plan(lines, size + 3.2, 2.0))
                else:
                    sub_plans.append(([], 0.0))
            sub_h = max((h for _, h in sub_plans), default=size + 3.5) + 2 * 3.0
            total_h = top_h + sub_h
            return (top_plans, sub_plans, top_h, sub_h), total_h

        def draw_grouped_header(gh):
            (top_plans, sub_plans, top_h, sub_h), total_h = gh
            y0 = self.y
            # Draw top spans and vertically centered ungrouped columns
            for c0, c1, g, (lines, lh) in top_plans:
                x0 = LEFT + sum(widths[:c0])
                span_w = sum(widths[c0:c1])
                if g is not None:
                    ty = y0 + (top_h - lh) / 2.0
                    for b, offset in lines:
                        self.place(b, x0 + (span_w - b.w) / 2.0, ty + offset)
                    # Thin partial rule under grouped header span (with slight horizontal inset)
                    self.rule(x0 + 2.5, y0 + top_h, x0 + span_w - 2.5, y0 + top_h, 0.45)
                else:
                    ty = y0 + (total_h - lh) / 2.0
                    for b, offset in lines:
                        self.place(b, x0 + (span_w - b.w) / 2.0, ty + offset)
            # Draw sub-header labels for grouped columns
            x = LEFT
            for ci, ((lines, lh), w) in enumerate(zip(sub_plans, widths)):
                if hdr_groups[ci] is not None:
                    sy = y0 + top_h + (sub_h - lh) / 2.0
                    for b, offset in lines:
                        self.place(b, x + (w - b.w) / 2.0, sy + offset)
                x += w
            self.y = y0 + total_h

        def draw(row, is_head=False, is_first_body=False):
            plans, height = row
            if isinstance(plans, tuple) and len(plans) == 2 and plans[0] == '__CAT__':
                lines, lh = plans[1]
                if not is_first_body:
                    self.rule(LEFT, self.y, RIGHT, self.y, 0.45)
                ty = self.y + (height - lh) / 2.0
                for b, offset in lines:
                    self.place(b, LEFT + (BODY - b.w) / 2.0, ty + offset)
                self.y += height
                self.rule(LEFT, self.y, RIGHT, self.y, 0.45)
                return
            x = LEFT
            self.y += ypad
            for (lines, _), w, al in zip(plans, widths, aligns):
                if is_head and al in ('C', 'R'):
                    for b, offset in lines:
                        self.place(b, x + (w - b.w) / 2.0, self.y + offset)
                elif al == 'R':
                    self.draw_lines(lines, x + pad, right_edge=x + w - pad)
                elif al == 'C':
                    for b, offset in lines:
                        self.place(b, x + (w - b.w) / 2.0, self.y + offset)
                else:
                    self.draw_lines(lines, x + pad)
                x += w
            self.y += height - ypad
            assert abs(x - RIGHT) < 1e-5

        head = plan_grouped_header() if has_group_hdr else plan(header, True)
        rows = [plan(c, False) for c in cells]
        out = {
            'source': [block.start, block.end], 'columns': len(header), 'pages': [], 'rows': [],
            'widths_pt': [round(w, 2) for w in widths], 'font_size': size,
        }
        first_line = block.end - len(rows) + 1
        start, first = None, 0
        while first < len(rows):
            cap = block.text + ('（续）' if first else '')
            caplines, ch = sample.line_plan(self.m.richlines(cap, 10.5, BODY, font='B'), 15.0)
            remain = sum(h for _, h in rows[first:])
            min_two = rows[first][1] + (rows[first + 1][1] if first + 1 < len(rows) else 0)
            payload = remain if (is_alg or remain < 245) else min_two
            self.room(2 + ch + 7 + head[1] + payload + tail)
            if start is None:
                start = self.anchor(label)
            p = self.page.number
            out['pages'].append(p)
            self.y += 2
            self.draw_lines(caplines, center=not is_alg)
            self.y += ch + 6
            self.rule(LEFT, self.y, RIGHT, self.y, 1.20)
            if has_group_hdr:
                draw_grouped_header(head)
            else:
                draw(head, is_head=True)
            self.rule(LEFT, self.y, RIGHT, self.y, 0.55)
            # Determine how many rows fit on this page, avoiding a 1-row orphan continuation
            j = first
            y_sim = self.y
            while j < len(rows) and y_sim + rows[j][1] + tail <= BOTTOM:
                y_sim += rows[j][1]
                j += 1
            if (len(rows) - j == 1) and (j - first >= 3):
                j -= 1  # push 2 rows to continuation page instead of 1 orphan row
            assert j > first
            for k in range(first, j):
                top_r = self.y
                draw(rows[k], is_head=False, is_first_body=(k == first))
                out['rows'].append({'line': first_line + k, 'page': p, 'top_pt': round(top_r, 2), 'bottom_pt': round(self.y, 2)})
            self.rule(LEFT, self.y, RIGHT, self.y, 1.20)
            self.y += tail
            first = j
            if first < len(rows):
                self.body(self.page.role)
        self.report['tables'][label] = out
        return start

    def emit(self, block):
        if block.kind == 'algorithm':
            start = self.table_block(block)
            self.spans.append((block, start, self.page))
            return
        super().emit(block)

    def preliminary_pages(self, title, author, advisor, _note=''):
        """Exact Zou Jiaxiang 2026 NPU SE Outer Cover, Inner Title Page, English Cover & Committee Page."""
        a, b = title.split('多目标', 1)
        lines = (a, '多目标' + b)

        # ---- Page 1: Official NPU Outer Cover ----
        self.new('外封面', outline='外封面')
        xl, mid, xr, y, row = 382, 444, 520, 82, 17.0
        for x in (xl, mid, xr):
            self.rule(x, y, x, y + 4 * row, 0.55)
        meta_rows = (
            ('学校代码', '' if self.blind else '10699'),
            ('分 类 号', 'TP391'),
            ('密 级', '公开'),
            ('学 号', '' if self.blind else ''),
        )
        for i, (label, val) in enumerate(meta_rows):
            self.rule(xl, y + i * row, xr, y + i * row, 0.55)
            self.text(label, (xl + mid) / 2, y + i * row + 12.0, 10.0, 'B', 'center')
            if val:
                self.text(val, (mid + xr) / 2, y + i * row + 12.0, 10.0, 'S', 'center')
        self.rule(xl, y + 4 * row, xr, y + 4 * row, 0.55)

        if not self.blind:
            self.text(self.school, W / 2, 198, 26, 'B', 'center')
            self.text('硕士学位论文', W / 2, 256, 26, 'B', 'center')
        else:
            self.text('硕士学位论文', W / 2, 228, 28, 'B', 'center')
            self.text('（双盲匿名评审版）', W / 2, 268, 15, 'S', 'center')

        self.text('题目', 100, 412, 20, 'B')
        for i, txt in enumerate(lines):
            self.text(txt, 329, 412 + 38 * i, 20.0, 'B', 'center')
            self.rule(158, 418 + 38 * i, 500, 418 + 38 * i, 0.60)

        self.text('作者', 214, 514, 15.5, 'B')
        if not self.blind:
            self.text(author, 316, 514, 15.5, 'S', 'center')
        self.rule(256, 519, 376, 519, 0.55)

        cover_fields = (
            ('专 业 领 域', '软件工程'),
            ('指 导 教 师', '' if self.blind else f'{advisor} 副教授'),
            ('培 养 单 位', '' if self.blind else '软件学院'),
            ('申 请 日 期', '2026 年 5 月'),
        )
        for i, (k, v) in enumerate(cover_fields):
            fy = 584 + i * 33
            self.text(k, 122, fy, 15.0)
            if v:
                self.text(v, 344, fy, 15.0, align='center')
            self.rule(215, fy + 5, 473, fy + 5, 0.55)

        # ---- Page 2: Blank verso ----
        self.new('封面背面空白')

        # ---- Page 3: Official NPU Chinese Inner Title Page ----
        self.new('中文内题名页', outline='中文内题名页')
        if not self.blind:
            self.text(' '.join(self.school), W / 2, 140, 22, 'S', 'center')
            self.text(' '.join('硕士学位论文'), W / 2, 194, 24, 'S', 'center')
        else:
            self.text(' '.join('硕士学位论文'), W / 2, 174, 24, 'S', 'center')
        self.text('题目：', 104, 402, 18.5)
        for i, txt in enumerate(lines):
            self.text(txt, 324, 402 + 40 * i, 19.5, 'S', 'center')
            self.rule(154, 408 + 40 * i, 494, 408 + 40 * i, 0.55)
        inner_fields = (
            ('专业领域：', '软件工程'),
            ('作　　者：', '' if self.blind else author),
            ('指导教师：', '' if self.blind else advisor),
        )
        for i, (k, v) in enumerate(inner_fields):
            fy = 600 + i * 38
            self.text(k, 174, fy, 15.0)
            if v:
                self.text(v, 338, fy, 15.0, align='center')
            self.rule(256, fy + 5, 420, fy + 5, 0.55)
        self.text('2026 年 5 月', W / 2, 748, 15.0, 'S', 'center')

        # ---- Page 4: Blank verso ----
        self.new('双面留白')

        # ---- Page 5: Official NPU English Title Page ----
        self.new('英文内题名页', outline='英文内题名页')
        for i, value in enumerate((
            'Title: Cross-View Multi-Object Consistency Alignment',
            'Method Based on Aerial-Ground Collaboration',
        )):
            self.text(value, W / 2, 148 + 30 * i, 16.0, 'B', 'center')
        en_author = 'ANONYMOUS' if self.blind else 'JIANGYU REN'
        en_advisor = 'ANONYMOUS' if self.blind else 'QIANRU WEI'
        en_univ = 'Anonymous University' if self.blind else 'Northwestern Polytechnical University'
        for value, fy, font in (
            ('By', 268, 'B'), (en_author, 296, 'S'),
            ('Under the Supervision of Associate Professor', 344, 'B'), (en_advisor, 372, 'S'),
            ('A Dissertation Submitted to', 486, 'S'),
            (en_univ, 514, 'S'),
            ('In Partial Fulfillment of The Requirement', 542, 'S'),
            ('For The Degree of', 570, 'S'),
            ('Master of Software Engineering', 598, 'S'),
        ):
            self.text(value, W / 2, fy, 13.8, font, 'center')
        if not self.blind:
            xian = core.joined((self.m.text('Xi', 13.5), self.m.text('’', 13.5, 'M'), self.m.text('an, P.R. China', 13.5)))
            self.place(xian, (W - xian.w) / 2, 706)
        self.text('May/2026', W / 2, 738, 13.5, 'S', 'center')

        # ---- Page 6: Blank verso ----
        self.new('双面留白')

        # ---- Page 7: Committee Table Page ----
        self.new('评阅及答辩委员会名单', outline='评阅及答辩委员会名单')
        self.text('学位论文评阅人和答辩委员会名单', W / 2, 108, 16.0, 'B', 'center')
        tx1, tx2, tx3, tx4 = LEFT, LEFT + 115, LEFT + 225, RIGHT
        y0, rh = 166, 30
        self.text('学位论文评阅人名单', LEFT, y0 - 12, 12.5, 'B')
        for r_idx in range(4):
            self.rule(tx1, y0 + r_idx * rh, tx4, y0 + r_idx * rh, 0.7)
        for cx in (tx1, tx2, tx3, tx4):
            self.rule(cx, y0, cx, y0 + 3 * rh, 0.7)
        for ci, hdr in enumerate(('姓　名', '职　称', '工作单位')):
            c_left = (tx1, tx2, tx3)[ci]
            c_right = (tx2, tx3, tx4)[ci]
            self.text(hdr, (c_left + c_right) / 2, y0 + 20, 11.5, 'B', 'center')
        for ri in (1, 2):
            self.text('全盲评阅', (tx1 + tx2) / 2, y0 + ri * rh + 20, 11.0, 'S', 'center')
            self.text('无', (tx2 + tx3) / 2, y0 + ri * rh + 20, 11.0, 'S', 'center')
            self.text('无', (tx3 + tx4) / 2, y0 + ri * rh + 20, 11.0, 'S', 'center')

        y1 = 318
        self.text('答辩委员会名单', LEFT, y1 - 12, 12.5, 'B')
        self.text('答辩日期　2026 年　　月　　日', RIGHT, y1 - 12, 11.5, 'S', 'right')
        dx1, dx2, dx3, dx4, dx5 = LEFT, LEFT + 86, LEFT + 186, LEFT + 290, RIGHT
        roles = ('主　席', '委　员', '委　员', '委　员', '秘　书')
        for r_idx in range(len(roles) + 2):
            self.rule(dx1, y1 + r_idx * rh, dx5, y1 + r_idx * rh, 0.7)
        for cx in (dx1, dx2, dx3, dx4, dx5):
            self.rule(cx, y1, cx, y1 + (len(roles) + 1) * rh, 0.7)
        for ci, hdr in enumerate(('答辩委员会', '姓　名', '职　称', '工作单位')):
            c_left = (dx1, dx2, dx3, dx4)[ci]
            c_right = (dx2, dx3, dx4, dx5)[ci]
            self.text(hdr, (c_left + c_right) / 2, y1 + 20, 11.2, 'B', 'center')
        for ri, role_lbl in enumerate(roles, start=1):
            self.text(role_lbl, (dx1 + dx2) / 2, y1 + ri * rh + 20, 11.0, 'S', 'center')

        # ---- Page 8: Blank verso ----
        self.new('双面留白')

    def declaration_page(self):
        if self.blind:
            return
        self.open_recto('学位论文声明书', '声明')
        self.y = 104
        self.anchor('学位论文声明书')
        self.text('西北工业大学学位论文知识产权声明书', W / 2, self.y, 15.5, 'B', 'center')
        self.y += 34
        p1 = (
            '本人完全了解学校有关保护知识产权的规定，即：研究生在校攻读学位期间论文工作的知识产权单位属于西北工业大学。'
            '学校有权保留并向国家有关部门或机构送交论文的复印件和电子版。本人允许论文被查阅和借阅。'
            '学校可以将本学位论文的全部或部分内容编入有关数据库进行检索，可以采用影印、缩印或扫描等复制手段保存和汇编本学位论文。'
            '同时本人保证，毕业后结合学位论文研究课题再撰写的文章一律注明作者单位为西北工业大学。'
        )
        self.prose(p1)
        self.y += 14
        self.text('学位论文作者签名：　　　　　　　　指导教师签名：', LEFT, self.y, 11.8)
        self.rule(LEFT + 106, self.y + 4, LEFT + 216, self.y + 4, 0.55)
        self.rule(LEFT + 322, self.y + 4, LEFT + 432, self.y + 4, 0.55)
        self.y += 28
        self.text('日　期：2026 年　　月　　日', RIGHT - 10, self.y, 11.8, 'S', 'right')
        self.y += 42
        self.rule(LEFT, self.y, RIGHT, self.y, 0.55, dashed=True)
        self.y += 46
        self.text('西北工业大学学位论文原创性声明', W / 2, self.y, 15.5, 'B', 'center')
        self.y += 34
        p2 = (
            '秉承学校严谨的学风和优良的科学道德，本人郑重声明：所呈交的学位论文，是本人在导师的指导下进行研究工作所取得的成果。'
            '尽我所知，除文中已经注明引用的内容和致谢的地方外，本论文不包含任何其他个人或集体已经公开发表或撰写过的研究成果。'
            '对本文的研究做出重要贡献的个人和集体，均已在文中以明确方式注明并表示感谢。'
            '本人完全意识到本声明的法律结果由本人承担。'
        )
        self.prose(p2)
        self.y += 14
        self.text('学位论文作者签名：', LEFT, self.y, 11.8)
        self.rule(LEFT + 106, self.y + 4, LEFT + 236, self.y + 4, 0.55)
        self.y += 28
        self.text('日　期：2026 年　　月　　日', RIGHT - 10, self.y, 11.8, 'S', 'right')


def compile_one(pkg_dir: Path, md_name: str, out_pdf: Path, out_meta: Path, *, blind: bool = False) -> dict:
    md_path = pkg_dir / md_name
    raw = md_path.read_bytes()
    source = [''] + raw.decode('utf-8').split('\n')
    title = source[1].removeprefix('# ')
    author, school, advisor = re.fullmatch(r'作者：([^。]+)。学校：([^。]+)。指导教师：([^。]+)。', source[3]).groups()

    pkg_dir = pkg_dir.resolve()
    rb.ROOT = pkg_dir
    rb.sample.ROOT = pkg_dir
    rb.SOURCE = md_path
    rb.sample.SOURCE = md_path
    rb.NOTICE = ''
    _orig_u = getattr(rb.core.pdf_base, '_orig_unicode_string', rb.core.pdf_base.unicode_string)
    rb.core.pdf_base._orig_unicode_string = _orig_u
    tag = '盲审匿名版' if blind else '西北工业大学硕士学位论文'
    rb.core.pdf_base.unicode_string = lambda s: _orig_u(s.replace(' · 仿样整本审阅版', f' · {tag}'))
    rb.ASSETS = {
        f'figures/{p.name}': sha256(p.read_bytes()).hexdigest()
        for p in sorted((pkg_dir / 'figures').iterdir())
        if p.suffix in ('.svg', '.png')
    }
    rb.SINGLE_LINE_CELLS = {}

    blocks = blocks_from_v20(source)
    headings = [b for b in blocks if b.kind == 'heading']
    assert len({b.label for b in blocks if b.label}) == sum(bool(b.label) for b in blocks)
    fig_paths = {b.path for b in blocks if b.kind == 'figure'}
    assert fig_paths == set(rb.ASSETS), f'Mismatch figures: {fig_paths ^ set(rb.ASSETS)}'

    cut = next(i for i, b in enumerate(blocks) if b.level == 1)
    english = next(i for i, b in enumerate(blocks) if b.text == 'Abstract')

    even_header = '' if blind else school
    book = NPUZouThesisBook(even_header, blind=blind)
    body_blocks = blocks[cut:]
    for idx_b, b in enumerate(body_blocks):
        if b.kind == 'prose' and idx_b + 1 < len(body_blocks) and body_blocks[idx_b + 1].kind == 'display':
            s_strip = b.text.rstrip()
            if s_strip.endswith(('：', ':')):
                nxt = body_blocks[idx_b + 1]
                saved_cnt = book.m.inline_count
                p_lines, p_h = sample.line_plan(book.m.richlines(b.text, 12.0, BODY, indent=24.0), 20.0)
                avail_d = BODY - (48 if book.eq_chapter else 1.5)
                _, d_h = sample.line_plan(book.m.display(nxt.text, 11.8, avail_d), 21, 4)
                book.m.inline_count = saved_cnt
                if p_h <= 130 and book.y + p_h + d_h + 24 > BOTTOM:
                    book.body(book.page.role)
        book.emit(b)
    book.declaration_page()
    body, book.pages = book.pages, []
    book.preliminary_pages(title, author, advisor)
    book.roman_start = len(book.pages) + 1
    book.abstract(blocks[:english])
    book.abstract(blocks[english:cut])

    # Zou Jiaxiang exact TOC: 摘 要, Abstract, 目 录, Ch1-Ch6 (H1/H2/H3), 参考文献, 附 录 (H2 only: 附录 A/B), 致 谢, 学术成果
    body_toc = []
    in_appendix = False
    for b in headings[2:]:
        if b.level == 1:
            in_appendix = (b.text == '附 录')
        if in_appendix and b.level >= 3:
            continue
        body_toc.append((b.text, b.text, b.level))
    toc_entries = [
        ('摘 要', '摘 要', 1),
        ('Abstract', 'Abstract', 1),
        ('目 录', '目 录', 1),
    ] + body_toc
    book.index('目 录', toc_entries)
    book.merge_body(body)
    linked = book.fill_indexes()
    bookmarks = ['摘 要', 'Abstract', '目 录'] + [b.text for b in headings if b.level == 1]
    if not blind:
        bookmarks.append('学位论文声明书')
    pdf_author = '' if blind else author
    doc = book.serialize_book(title, pdf_author, linked, bookmarks)

    assert rb.sample.read_sample(doc) == [''.join(p.text) for p in book.pages]
    assert all(not p.ops for p in book.pages if '留白' in p.role or '空白' in p.role)

    # Hard assertion: ZERO literal '**' in rendered PDF text!
    full_txt = '\n'.join(''.join(p.text) for p in book.pages)
    assert '**' not in full_txt, 'Literal ** found in rendered PDF text!'

    if blind:
        for forbidden in ('任姜毓', '魏倩茹', '魏老师', 'Jiangyu', 'Qianru', 'JIANGYU', 'QIANRU',
                          'Northwestern Polytechnical', '西北工业大学', '软件学院', 'lab-44', '10699'):
            assert forbidden not in full_txt, f'Blind PDF text leaked: {forbidden}'
            assert forbidden.encode('utf-8') not in doc, f'Blind PDF bytes leaked: {forbidden}'

    report = book.report
    report['cross_references'] = resolve_references_v20(blocks, book.targets)
    if report['cross_references']['unresolved']:
        raise ValueError(f"Unresolved numbered references: {report['cross_references']['unresolved']}")
    assert book.m.inline_count == sum(s.count(r'\(') for s in source)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(doc)
    docx_path = pkg_dir / '任姜毓_硕士学位论文_可编辑版.docx'
    report.update(
        source_sha256=sha256(raw).hexdigest(),
        pdf_sha256=sha256(doc).hexdigest(),
        docx_sha256=sha256(docx_path.read_bytes()).hexdigest() if (not blind and docx_path.exists()) else None,
        bytes=len(doc),
        inline_formulas=book.m.inline_count,
        numbered_equations=sum(1 for d in report['displays'] if d.get('eq_num')),
        roman_start=book.roman_start,
        chapter_start=book.chapter_start,
        total_pages=len(book.pages),
        blind=blind,
    )
    out_meta.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"SUCCESS {'BLIND' if blind else 'NPU-OFFICIAL'} PDF: {len(book.pages)} pages, {len(doc):,} B, "
          f"eqs={report['numbered_equations']}, SHA-256 {report['pdf_sha256'][:16]}, unresolved=0, literal_**=0")
    return report


if __name__ == '__main__':
    pkg = Path('/tmp/rjy_thesis_pkg')
    compile_one(pkg, '论文主稿.md', pkg / '任姜毓_硕士学位论文_西工大版.pdf', pkg / 'build_meta.json', blind=False)
    compile_one(pkg, '论文主稿_盲审匿名版.md', pkg / '硕士学位论文_盲审匿名版.pdf', pkg / 'build_meta_blind.json', blind=True)
