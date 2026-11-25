import sys;sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
d=Document('Adaptive_Tutoring_Theory_and_Architecture_Report.docx')
for i,p in enumerate(d.paragraphs):
 if p._p.xpath('.//w:drawing'): print(i,p.style.name,repr(p.text))
