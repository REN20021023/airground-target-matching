#!/usr/bin/env python3
"""Assemble v1.0 thesis Markdown (Zou Jiaxiang 2026 NPU SE template alignment + v16->v20 Guide)."""
from __future__ import annotations

from pathlib import Path
import re
import sys

sys.path.insert(0, '/root/rjy/work')
from build_v5_thesis import convert_dollar_math  # noqa: E402

V20 = Path('/root/rjy/thesis_v1')
SEC_DIR = V20 / 'sections'
ORDER = [
    '00_frontmatter.md',
    '01_ch1_intro.md',
    '02_ch2_theory.md',
    '03_ch3_spatial.md',
    '04_ch4_temporal.md',
    '05_ch5_system.md',
    '06_ch6_conclusion.md',
    '07_references.md',
    '08_appendix.md',
    '09_ack_pubs.md',
]


def make_blind_text(full: str) -> str:
    """Create a 100% double-blind anonymized copy (zero student/advisor/school identifiers)."""
    s = full
    s = s.replace('作者：任姜毓。学校：西北工业大学。指导教师：魏倩茹。', '作者：匿名。学校：匿名高校。指导教师：匿名。')
    s = s.replace('西北工业大学软件学院', '本学院')
    s = s.replace('软件学院', '本学院')
    s = s.replace('西北工业大学', '本校')
    s = s.replace('我的导师魏倩茹副教授', '我的指导教师')
    s = s.replace('魏倩茹副教授', '我的指导教师')
    s = s.replace('魏老师', '导师')
    s = s.replace('任姜毓', '匿名作者')
    s = s.replace('魏倩茹', '匿名导师')
    for bad in ('任姜毓', '魏倩茹', '魏老师', 'Jiangyu', 'Qianru', '西北工业大学', '软件学院', 'lab-44'):
        assert bad.lower() not in s.lower(), f'Leak in blind markdown: {bad}'
    return s


def sync_figures() -> int:
    dst_dir = V20 / 'figures'
    return len([p for p in dst_dir.iterdir() if p.suffix in ('.svg', '.png')])


def assemble() -> tuple[Path, Path]:
    parts = []
    for name in ORDER:
        raw = (SEC_DIR / name).read_text(encoding='utf-8').strip()
        raw = convert_dollar_math(raw)
        parts.append(raw)
    full = '\n\n'.join(parts) + '\n'
    out_md = V20 / '论文主稿.md'
    out_md.write_text(full, encoding='utf-8')

    blind_md = V20 / '论文主稿_盲审匿名版.md'
    blind_md.write_text(make_blind_text(full), encoding='utf-8')

    toc_lines = ['# 目 录\n']
    in_appendix = False
    for ln in full.splitlines():
        m = re.fullmatch(r'(#{1,3}) (\S.*)', ln)
        if m and m[2] != '基于空地协同的跨视角多目标一致性对齐方法研究':
            lvl = len(m[1])
            if lvl == 1:
                in_appendix = (m[2] == '附 录')
            if in_appendix and lvl >= 3:
                continue
            toc_lines.append('  ' * (lvl - 1) + f'- {m[2]}')
    (V20 / '论文目录.md').write_text('\n'.join(toc_lines) + '\n', encoding='utf-8')
    return out_md, blind_md


def main() -> None:
    fig_cnt = sync_figures()
    out_md, blind_md = assemble()
    txt = out_md.read_text(encoding='utf-8')
    zh = len(re.findall(r'[\u4e00-\u9fff]', txt))
    m_zh_abs = re.search(r'## 摘 要\n+(.*?)\n+## Abstract', txt, re.S)
    zh_abs = len(re.findall(r'[\u4e00-\u9fff]', m_zh_abs.group(1))) if m_zh_abs else 0
    m_en_abs = re.search(r'## Abstract\n+(.*?)\n+# 第 1 章', txt, re.S)
    en_abs = len(re.findall(r'[A-Za-z0-9\'-]+', m_en_abs.group(1))) if m_en_abs else 0
    imgs = re.findall(r'!\[.*?\]\((.*?)\)', txt)
    missing = [p for p in imgs if not (V20 / p).exists()]
    print(f'Assembled v1.0: lines={txt.count(chr(10))+1}, total_zh={zh:,}, zh_abstract={zh_abs}, en_abstract_words={en_abs}')
    print(f'Figures synced={fig_cnt}, referenced={len(imgs)}, missing={len(missing)}')
    print('=== 论文目录.md ===')
    print((V20 / '论文目录.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
