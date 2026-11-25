from docx import Document
import pdfplumber
for path in [r'C:\Users\acer\OneDrive\Desktop\Report_midterm_Raashi.docx', r'C:\Users\acer\OneDrive\Documents\major_project\adaptive_tutoring_SLM_RL\Adaptive_Tutoring_Theory_and_Architecture_Report.docx']:
 d=Document(path)
 print('\nDOCX',path,'sections',len(d.sections),'paragraphs',len(d.paragraphs),'tables',len(d.tables))
 for p in d.paragraphs:
  if p.text.strip(): print(p.style.name,repr(p.text[:300]))
 for s in d.sections: print('SECTION',s.page_width,s.page_height,s.top_margin,s.bottom_margin,s.left_margin,s.right_margin)
with pdfplumber.open(r'C:\Users\acer\Downloads\SafeRoutePlanner_Sonia_Panel2.pdf') as pdf:
 print('\nPDF pages',len(pdf.pages))
 for i,p in enumerate(pdf.pages): print('\nPAGE',i+1, (p.extract_text() or '')[:3500])
