import sys;sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
p=Document('Adaptive_Tutoring_Theory_and_Architecture_Report.docx')
for i,x in enumerate(p.paragraphs):
 if 58<=i<=128: print(i,x.style.name,repr(x.text), 'drawing',bool(x._p.xpath('.//w:drawing')))
