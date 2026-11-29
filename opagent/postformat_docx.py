# -*- coding: utf-8 -*-
"""对 pandoc 产出的 docx 做后处理，逐项满足中文期刊排版硬指标。

pandoc 会把自己的直接格式写进每个 run，覆盖 reference.docx 的样式，
所以必须在成品上直接改 run 级与表级的 OOXML。
"""
import os, re, copy
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

P = r"D:\coding\github_self\ruY9527\opagent\OpAgent_design_draft.docx"
doc = Document(P)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def q(tag):
    return qn("w:" + tag)


# ---------------------------------------------------------------- run 级
def fix_run(r, size_half_pt=24):
    rPr = r.find(q("rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        r.insert(0, rPr)

    # 字体
    rFonts = rPr.find(q("rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(q("ascii"), "Times New Roman")
    rFonts.set(q("hAnsi"), "Times New Roman")
    rFonts.set(q("eastAsia"), "宋体")
    rFonts.set(q("cs"), "Times New Roman")

    # 字号：w:sz / w:szCs 单位为半磅
    for tag in ("sz", "szCs"):
        el = rPr.find(q(tag))
        if el is None:
            el = OxmlElement("w:" + tag)
            rPr.append(el)
        el.set(q("val"), str(size_half_pt))


def is_heading_par(p):
    pPr = p.find(q("pPr"))
    if pPr is None:
        return False
    ps = pPr.find(q("pStyle"))
    if ps is None:
        return False
    v = ps.get(q("val")) or ""
    return v.lower().startswith("heading") or v.lower() == "title"


def fix_paragraph_runs(p, size_half_pt=24):
    for r in p.findall(q("r")):
        fix_run(r, size_half_pt)
        # 上标 run 里的字号要小一号
        rPr = r.find(q("rPr"))
        vert = rPr.find(q("vertAlign")) if rPr is not None else None
        if vert is not None and vert.get(q("val")) == "superscript":
            for tag in ("sz", "szCs"):
                el = rPr.find(q(tag))
                if el is not None:
                    el.set(q("val"), "18")   # 9pt


# ---------------------------------------------------------------- 段落级
def set_par_format(p, first_indent=480, line=360, before=0, after=0):
    pPr = p.find(q("pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr")
        p.insert(0, pPr)

    # 行距 1.5 倍 = 360 twips（行高 240 的 1.5 倍）
    spacing = pPr.find(q("spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        pPr.append(spacing)
    spacing.set(q("line"), str(line))
    spacing.set(q("lineRule"), "auto")
    spacing.set(q("before"), str(before))
    spacing.set(q("after"), str(after))

    # 首行缩进 2 字符：w:firstLineChars=200 同时给 w:firstLine=480 兜底
    ind = pPr.find(q("ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(q("firstLine"), str(first_indent))
    ind.set(q("firstLineChars"), "200")


# ---------------------------------------------------------------- 三线表
def set_three_line(tbl):
    tblPr = tbl.find(q("tblPr"))
    if tblPr is None:
        tblPr = OxmlElement("w:tblPr")
        tbl.insert(0, tblPr)

    # 删掉已有边框
    for old in tblPr.findall(q("tblBorders")):
        tblPr.remove(old)

    borders = OxmlElement("w:tblBorders")
    spec = {
        "top": ("single", "12"),      # 顶线粗
        "bottom": ("single", "12"),   # 底线粗
        "insideH": ("single", "6"),   # 表内横线细
        "left": ("none", "0"),
        "right": ("none", "0"),
        "insideV": ("none", "0"),
    }
    for side, (val, sz) in spec.items():
        el = OxmlElement("w:" + side)
        el.set(q("val"), val)
        el.set(q("sz"), sz)
        el.set(q("space"), "0")
        el.set(q("color"), "000000")
        borders.append(el)
    tblPr.append(borders)


# ---------------------------------------------------------------- 参考文献悬挂缩进
def set_hanging(p, hanging=480):
    pPr = p.find(q("pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr")
        p.insert(0, pPr)
    ind = pPr.find(q("ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(q("hanging"), str(hanging))
    ind.set(q("left"), str(hanging))
    if ind.get(q("firstLine")) is not None:
        del ind.attrib[q("firstLine")]
    if ind.get(q("firstLineChars")) is not None:
        del ind.attrib[q("firstLineChars")]


body = doc.element.body

# 1) 先把所有段落与表格里的 run 修一遍
for p in body.iter(q("p")):
    pass

all_pars = list(body.iter(q("p")))
print("段落总数:", len(all_pars))

in_refs = False
ref_count = 0
for p in all_pars:
    heading = is_heading_par(p)
    # 判断是否进入参考文献区
    text = "".join(t.text or "" for t in p.iter(q("t")))
    if text.strip().startswith("参考文献"):
        in_refs = True
    elif heading and in_refs:
        in_refs = False

    if heading:
        # 标题不加首行缩进
        set_par_format(p, first_indent=0, line=360, before=240, after=120)
        for r in p.findall(q("r")):
            fix_run(r, 30)      # 标题 15pt
    elif in_refs and re.match(r"^\[\d+\]", text.strip()):
        set_par_format(p, first_indent=0, line=300, before=0, after=0)
        set_hanging(p, 480)
        ref_count += 1
        for r in p.findall(q("r")):
            fix_run(r, 21)      # 文献 10.5pt
    else:
        set_par_format(p, first_indent=480, line=360)
        for r in p.findall(q("r")):
            fix_run(r, 24)      # 正文 12pt

print("参考文献条目:", ref_count)

# 2) 三线表 + 表内字号
tbls = body.findall(q("tbl"))
for tbl in tbls:
    set_three_line(tbl)
    for p in tbl.iter(q("p")):
        set_par_format(p, first_indent=0, line=240, before=0, after=0)
        for r in p.findall(q("r")):
            fix_run(r, 18)      # 表内 9pt
print("表格数:", len(tbls))

# 3) 图片/公式段落不加缩进
doc.save(P)
print("已保存")
