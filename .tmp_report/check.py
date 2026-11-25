import sys;sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
d=Document('Endsem_Report_Adaptive_Tutoring_Raashi.docx')
for i,p in enumerate(d.paragraphs):
 if 60<=i<=92 or (105<=i<=141) or i>=146: print(i,p.style.name,repr(p.text[:220]),'img',bool(p._p.xpath('.//w:drawing')))
