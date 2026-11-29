# -*- coding: utf-8 -*-
"""生成中文期刊体例的 reference.docx，并用 pandoc 产出终稿 .docx。

注意：中间文件 OpAgent_pandoc.md 可能已被上一次运行写入（上标已转换）。
本脚本改成「只从源稿重新生成中间件」，保证幂等。
"""
import io, os, re, subprocess

ROOT = r"D:\coding\github_self\ruY9527\opagent"
SRC = os.path.join(ROOT, "OpAgent_manuscript.md")
MID = os.path.join(ROOT, "OpAgent_pandoc.md")
REF = os.path.join(ROOT, "reference.docx")
OUT = os.path.join(ROOT, "OpAgent_design_draft.docx")

# ------------------------------------------------ 1. 幂等生成中间件
s = io.open(SRC, encoding="utf-8").read()

# 源稿里是 ^[1,2]（pandoc 会当成内联脚注），必须转成上标 ^\[1,2\]^
# 若源稿已被污染成 ^\[1,2\]^，先还原，再统一转换
s = re.sub(r"\^\\\[([0-9,]+)\\\]\^", r"^[\1]", s)
n = len(re.findall(r"\^\[[0-9,]+\]", s))
s = re.sub(r"\^\[([0-9,]+)\]", lambda m: "^\\[" + m.group(1) + "\\]^", s)
print("上标引用转换:", n)
assert "^\\[" in s

# 多余标题层级：把「## 参考文献」之前的「---」分隔保留，pandoc 会渲染成横线
io.open(MID, "w", encoding="utf-8", newline="\n").write(s)

# ------------------------------------------------ 2. reference.docx
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_fonts(style, ascii_font, ea_font, size_pt):
    style.font.name = ascii_font
    style.font.size = Pt(size_pt)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr, val in (("w:ascii", ascii_font), ("w:hAnsi", ascii_font),
                      ("w:eastAsia", ea_font), ("w:cs", ascii_font)):
        rFonts.set(qn(attr), val)


doc = Document()

st = doc.styles["Normal"]
set_fonts(st, "Times New Roman", "宋体", 12)
pf = st.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.first_line_indent = Pt(24)

for name, size in (("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 12)):
    try:
        h = doc.styles[name]
    except KeyError:
        continue
    set_fonts(h, "Times New Roman", "黑体", size)
    h.font.bold = True
    h.font.color.rgb = None
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.first_line_indent = Pt(0)
    h.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE

try:
    t = doc.styles["Title"]
    set_fonts(t, "Times New Roman", "黑体", 18)
    t.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.first_line_indent = Pt(0)
except KeyError:
    pass

doc.add_paragraph("reference")
doc.save(REF)
print("reference.docx:", os.path.getsize(REF), "bytes")

# ------------------------------------------------ 3. pandoc
cmd = ["pandoc", MID,
       "-f", "markdown+pipe_tables+tex_math_dollars+raw_tex",
       "-t", "docx",
       "--reference-doc", REF,
       "-o", OUT]
r = subprocess.run(cmd, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print("pandoc rc =", r.returncode)
if r.stderr.strip():
    print("stderr:", r.stderr[:2000])
if os.path.exists(OUT):
    print("输出:", OUT, os.path.getsize(OUT), "bytes")
