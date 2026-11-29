# -*- coding: utf-8 -*-
"""中文语境的半角直引号统一为中文弯引号（全角）。"""
import io, re

P = r"D:\coding\github_self\ruY9527\opagent\OpAgent_manuscript.md"
s = io.open(P, encoding="utf-8").read()

QUOTE = chr(34)
LDQ = chr(0x201C)
RDQ = chr(0x201D)


def fix_line(line):
    out = []
    open_q = True
    for ch in line:
        if ch == QUOTE:
            out.append(LDQ if open_q else RDQ)
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


lines = s.split("\n")
res = []
for ln in lines:
    if re.search(r"[\u4e00-\u9fff]", ln) and QUOTE in ln:
        ln = fix_line(ln)
    res.append(ln)

s = "\n".join(res)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

print("剩余半角双引号:", s.count(QUOTE))
print("中文左引号:", s.count(LDQ), "右引号:", s.count(RDQ))
