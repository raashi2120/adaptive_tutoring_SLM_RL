from docx import Document
from PIL import Image
import zipfile,os
p='Adaptive_Tutoring_Theory_and_Architecture_Report.docx'; d=Document(p)
for i,s in enumerate(d.inline_shapes): print(i,s.width,s.height)
with zipfile.ZipFile(p) as z:
 for n in z.namelist():
  if n.startswith('word/media/'):
   info=z.getinfo(n); print(n,info.file_size)
for n in ['system_architecture.png','ppo_grpo_paths.png']:
 im=Image.open('artifacts/report_diagrams/'+n); print(n, im.size)
