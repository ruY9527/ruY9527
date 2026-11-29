# -*- coding: utf-8 -*-
"""补齐最后一条参考文献的悬挂缩进。

审计显示"文献 26 条、悬挂缩进 25 条"——多出来的那一条是参考文献区首行
（正文里的"参考文献"标题被算进去了），或某条因正则未匹配到 ^[n] 开头。
本脚本按"位于参考文献区内的段落"逐条强制设置，保证全部命中。
"""
import re
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

P = r"D:\coding\github_self\ruY9527\opagent\OpAgent_design_draft.docx"
doc = Document(P)


def q(t):
    return qn("w:" + t)


body = doc.element.body
pars = list(body.iter(q("p")))

# 找"参考文献"标题位置
start = None
for idx, p in enumerate(pars):
    txt = "".join(t.text or "" for t in p.iter(q("t"))).strip()
    if txt == "参考文献":
        start = idx
        break
print("参考文献标题段索引:", start)

if start is None:
    raise SystemExit("未找到参考文献标题")

count = 0
for p in pars[start + 1:]:
    txt = "".join(t.text or "" for t in p.iter(q("t"))).strip()
    if txt.startswith("附：") or txt.startswith("附 "):
        break
    if not txt:
        continue
    pPr = p.find(q("pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr")
        p.insert(0, pPr)
    ind = pPr.find(q("ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    # 清掉首行缩进，改成左缩进 + 悬挂
    for attr in ("firstLine", "firstLineChars"):
        if ind.get(q(attr)) is not None:
            del ind.attrib[q(attr)]
    ind.set(q("left"), "420")
    ind.set(q("leftChars"), "0")
    ind.set(q("hanging"), "420")
    count += 1

print("强制设置悬挂缩进的段落数:", count)
doc.save(P)
print("已保存")
