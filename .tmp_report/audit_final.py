from docx import Document
from pathlib import Path
p=Path('Endsem_Report_Adaptive_Tutoring_Raashi.docx'); d=Document(p)
print('size',p.stat().st_size,'paragraphs',len(d.paragraphs),'embedded images',len(d.inline_shapes))
for x in d.paragraphs:
 if x.style.name=='Heading 1': print('CHAPTER',x.text)
print('figure captions',[x.text for x in d.paragraphs if x.style.name=='Caption'])
print('references',[x.text[:12] for x in d.paragraphs if x.text.startswith('[')])
print('forbidden headings',[x.text for x in d.paragraphs if x.style.name.startswith('Heading') and any(y in x.text.lower() for y in ['results','discussion','conclusion'])])
print('pages',len(d.sections),'page-num-fields',sum(1 for s in d.sections for f in s.footer._element.xpath('.//w:fldChar')))
