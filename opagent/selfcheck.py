# -*- coding: utf-8 -*-
"""终稿自检：机械核查清单。

核查项：
  1. 是否还有编造的结果数字（形如 提升 X dB / 达到 XX%）
  2. 引用编号与文献表是否双向对应（无跳号、无悬空）
  3. 是否残留 pandoc 脚注语法
  4. 文件完整性
"""
import io, re, os

ROOT = r"D:\coding\github_self\ruY9527\opagent"
MD = os.path.join(ROOT, "OpAgent_manuscript.md")
DOCX = os.path.join(ROOT, "OpAgent_design_draft.docx")

s = io.open(MD, encoding="utf-8").read()

print("=" * 60)
print("1) 结果性数字扫描")
# 找"提升/达到/降低 + 数字"的模式
pats = [
    r"(提升|降低|提高|下降)[^，。；]{0,12}\d+(\.\d+)?\s*(dB|%|个百分点|度)",
    r"达到\s*\d+(\.\d+)?\s*(dB|%|个百分点)",
    r"PSNR\s*(提升|达到)\s*[\d.]+",
]
hits = []
for p in pats:
    for m in re.finditer(p, s):
        hits.append(m.group(0))
print("   命中:", len(hits))
for h in hits:
    print("     ", h)

print()
print("2) 引用编号与文献表对应")
cites = set()
for m in re.finditer(r"\^\\?\[([0-9,]+)\\?\]", s):
    for n in m.group(1).split(","):
        cites.add(int(n))
refs = set(int(m.group(1)) for m in re.finditer(r"^\[(\d+)\]\s", s, re.M))
print("   正文引用编号:", sorted(cites))
print("   文献表编号:", sorted(refs))
print("   悬空引用（引用了但表里没有）:", sorted(cites - refs))
print("   未被引用（表里有但正文没引）:", sorted(refs - cites))
gaps = [n for n in range(1, max(refs) + 1) if n not in refs] if refs else []
print("   文献表跳号:", gaps)

print()
print("3) pandoc 脚注语法残留")
fn = re.findall(r"\^\[[0-9,]+\]", s)
print("   未转换的 ^[n] 数量:", len(fn))

print()
print("4) 结构统计")
print("   总字符数:", len(s))
print("   表格数:", len(re.findall(r"^\*\*表 [IVX]+", s, re.M)))
print("   公式数:", len(re.findall(r"\\tag\{\d+\}", s)))
print("   附录数:", len(re.findall(r"^## 附录", s, re.M)))

print()
print("5) 文件")
for f in (MD, DOCX):
    if os.path.exists(f):
        print(f"   OK  {os.path.basename(f):32s} {os.path.getsize(f):>8d} bytes")
    else:
        print(f"   MISSING {f}")
