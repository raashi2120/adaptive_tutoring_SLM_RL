from docx import Document
from pathlib import Path
p=Path('Endsem_Report_Adaptive_Tutoring_Raashi_Final.docx'); d=Document(p)
chapters=[x.text for x in d.paragraphs if x.style.name=='Heading 1']
refs=[x.text for x in d.paragraphs if x.text.startswith('[')]
caps=[x.text for x in d.paragraphs if x.style.name=='Caption']
print('exists',p.exists(),'bytes',p.stat().st_size,'images',len(d.inline_shapes))
print('chapters',chapters)
print('captions',caps)
print('references in order',[x[:3] for x in refs])
print('results/discussion/conclusion headings',[x for x in chapters if any(k in x.lower() for k in ('result','discussion','conclusion'))])
