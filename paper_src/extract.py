import pymupdf, sys, json
doc = pymupdf.open(r"D:\coding\github_self\ruY9527\paper_src\PaAgent.pdf")
print("PAGES", doc.page_count)
out=[]
for i,pg in enumerate(doc):
    t=pg.get_text("text")
    out.append(f"\n===== PAGE {i+1} =====\n"+t)
open(r"D:\coding\github_self\ruY9527\paper_src\paagent_raw.txt","w",encoding="utf-8").write("".join(out))
print("CHARS", sum(len(x) for x in out))
