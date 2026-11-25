from docx import Document
import pdfplumber, json
for path in [r'C:\Users\acer\OneDrive\Desktop\Report_midterm_Raashi.docx',r'Adaptive_Tutoring_Theory_and_Architecture_Report.docx']:
 d=Document(path)
 print('\nDOCX',path,'paras',len(d.paragraphs),'tables',len(d.tables),'inline_shapes',len(d.inline_shapes))
 for i,p in enumerate(d.paragraphs):
  if p.text.strip(): print(i,p.style.name,repr(p.text[:500]))
 print('SECTION',[(s.page_width,s.page_height,s.top_margin,s.bottom_margin,s.left_margin,s.right_margin) for s in d.sections])
with pdfplumber.open(r'C:\Users\acer\Downloads\SafeRoutePlanner_Sonia_Panel2.pdf') as pdf:
 print('\nPDF pages',len(pdf.pages))
 for i,p in enumerate(pdf.pages): print('\nPAGE',i+1,(p.extract_text() or '')[:2500])
