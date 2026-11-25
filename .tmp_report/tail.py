import sys; sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
import pdfplumber
p='Adaptive_Tutoring_Theory_and_Architecture_Report.docx'; d=Document(p)
print('REPORT END / THEORY:')
for i,x in enumerate(d.paragraphs):
 if i>=120 and x.text.strip(): print(i,x.style.name,x.text)
print('SHAPES',len(d.inline_shapes))
for t in d.tables:
 for row in t.rows: print('TABLE',' | '.join(c.text for c in row.cells))
with pdfplumber.open(r'C:\Users\acer\Downloads\SafeRoutePlanner_Sonia_Panel2.pdf') as pdf:
 print('PDF PAGES',len(pdf.pages))
 for i,x in enumerate(pdf.pages): print('\nPDF PAGE',i+1,'\n',(x.extract_text() or '')[:3000])
