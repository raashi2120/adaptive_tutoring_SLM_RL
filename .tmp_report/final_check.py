from docx import Document
from pathlib import Path
p=Path('Endsem_Report_Adaptive_Tutoring_Raashi.docx'); d=Document(p)
print('DOCX bytes',p.stat().st_size,'paragraphs',len(d.paragraphs),'inline images',len(d.inline_shapes))
print('Chapters:', ' | '.join(x.text for x in d.paragraphs if x.style.name=='Heading 1'))
print('Captions:', ' | '.join(x.text for x in d.paragraphs if x.style.name=='Caption'))
print('Refs:',sum(x.text.startswith('[') for x in d.paragraphs))
