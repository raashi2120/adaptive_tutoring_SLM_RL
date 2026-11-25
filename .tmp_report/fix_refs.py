from docx import Document
from docx.oxml import OxmlElement
p='Endsem_Report_Adaptive_Tutoring_Raashi.docx'; d=Document(p)
for i in range(len(d.paragraphs)-1,-1,-1):
 x=d.paragraphs[i]
 if x.text.startswith('[5] ') or x.text.startswith('[6] '): x._element.getparent().remove(x._element)
ref4=next(x for x in d.paragraphs if x.text.startswith('[4] '))
for text in [
 '[5] J. Schulman et al., “Proximal Policy Optimization Algorithms,” arXiv preprint arXiv:1707.06347, 2017.',
 '[6] DeepSeek-AI, “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,” arXiv preprint arXiv:2402.03300, 2024.'
]:
 new=OxmlElement('w:p'); ref4._p.addnext(new)
 from docx.text.paragraph import Paragraph
 para=Paragraph(new,ref4._parent); para.style='Normal'; para.add_run(text); ref4=para
d.save(p)
print('fixed references')
