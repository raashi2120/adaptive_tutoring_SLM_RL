from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from docx import Document
from docx.shared import Inches
p=Path('.tmp_report'); font_path=Path(r'C:\Windows\Fonts\arial.ttf'); bold_path=Path(r'C:\Windows\Fonts\arialbd.ttf')
N='#17365D'; I='#202833'; B='#DCEAF7'; G='#E4F1DF'; Y='#FFF0CC'; L='#EEE7F8'; P='#F5F8FC'; M='#53657A'; W='#FFFFFF'
def F(n,b=False):return ImageFont.truetype(str(bold_path if b else font_path),n)
def box(d,xy,title,lines,fill=B,fs=24):
 d.rounded_rectangle(xy,radius=22,fill=fill,outline=N,width=4); x1,y1,x2,y2=xy; h=fs+12; total=h*(len(lines)+1); y=(y1+y2-total)//2
 for txt,b in [(title,True)]+[(x,False) for x in lines]:
  f=F(fs,b); bb=d.textbbox((0,0),txt,font=f); d.text(((x1+x2-bb[2]+bb[0])//2,y),txt,font=f,fill=I if b else M); y+=h
def ar(d,a,b,width=5):
 import math
 d.line((a,b),fill=N,width=width); an=math.atan2(b[1]-a[1],b[0]-a[0]); q=18
 d.polygon([b,(b[0]-q*math.cos(an-.52),b[1]-q*math.sin(an-.52)),(b[0]-q*math.cos(an+.52),b[1]-q*math.sin(an+.52))],fill=N)
# architecture diagram with separated data paths and clear feedback loops
im=Image.new('RGB',(1900,1320),W);d=ImageDraw.Draw(im);d.text((60,34),'Adaptive tutoring system architecture',font=F(43,True),fill=N)
for y1,y2,label in [(105,400,'OFFLINE DATA AND REPRESENTATION PREPARATION'),(425,590,'GAT REPRESENTATION PRETRAINING'),(615,1285,'GRAPH-CONDITIONED SIMULATED TUTORING')]:
 d.rounded_rectangle((55,y1,1845,y2),radius=24,fill=P,outline='#BCCBDD',width=3);d.text((82,y1+15),label,font=F(24,True),fill=M)
box(d,(90,190,420,300),'Interaction history',['chronological events','learner-level splits'],B,22)
box(d,(500,190,850,300),'Temporal state builder',['prefix through t','no future-event features'],B,22)
box(d,(1320,190,1795,300),'Local graph + features',['concept-centered neighborhood','16 structural and learner features'],B,22)
box(d,(970,305,1250,380),'KG loader + validator',['Neo4j or stored snapshot'],L,20)
ar(d,(420,245),(500,245)); ar(d,(850,220),(1320,220)); ar(d,(1250,342),(1310,292))
# KG to graph relation clearly labeled and routed
ar(d,(1250,355),(1320,275))
box(d,(230,480,760,560),'GAT pretraining',['next-interaction correctness'],G,22)
box(d,(1125,480,1660,560),'Frozen GAT checkpoint',['128-dimensional node embeddings'],Y,22)
ar(d,(760,520),(1125,520)); ar(d,(1555,300),(1555,480))
# policy training loop
box(d,(85,700,350,825),'Learner state',['prefix + target concept','local graph'],B,20)
box(d,(420,700,680,825),'Frozen GAT',['current-concept','representation'],G,20)
box(d,(750,700,1030,825),'Projection + Qwen',['graph token + text','LoRA adapters train'],Y,20)
box(d,(1100,700,1390,825),'Tutor action + response',['Quiz / Practice / Hint','Feedback / Example'],B,20)
box(d,(1460,700,1780,825),'Learner simulator',['sampled quiz outcome','mastery + next state'],G,20)
for a,b in [((350,762),(420,762)),((680,762),(750,762)),((1030,762),(1100,762)),((1390,762),(1460,762))]:ar(d,a,b)
d.line((1390,560,1390,660,550,660,550,700),fill=N,width=5);ar(d,(550,660),(550,700))
box(d,(1080,900,1450,1025),'Optional frozen LLM judge',['minimal context + action/response','no simulator outcome'],L,19)
box(d,(1510,900,1790,1025),'Training reward',['simulator reward +','weighted judge shaping'],Y,20)
ar(d,(1245,825),(1245,900)); ar(d,(1450,960),(1510,960)); ar(d,(1620,825),(1620,900))
box(d,(475,1080,1060,1190),'PPO or GRPO optimizer',['updates Qwen LoRA and projection; GAT stays frozen'],G,22)
# reward to optimizer; optimizer updates projection/Qwen, not frozen encoder
ar(d,(1650,1025),(1650,1135)); d.line((1650,1135,1060,1135),fill=N,width=5); ar(d,(1060,1135),(1040,1135))
d.line((790,1080,790,850),fill=N,width=5); ar(d,(790,850),(890,825))
# next state loop routed around all blocks on right and bottom edges
start=(1780,760);d.line((start,(1820,760),(1820,1245),(210,1245)),fill=N,width=5);ar(d,(210,1245),(210,825))
d.text((600,1252),'Next learner state and interaction history',font=F(20),fill=M)
im.save(p/'system_architecture_endsem.png')
# optimization diagram: preserve clear lanes and non-overlap
im=Image.new('RGB',(1900,980),W);d=ImageDraw.Draw(im);d.text((60,35),'Policy optimization paths in the tutoring framework',font=F(42,True),fill=N)
box(d,(55,400,340,565),'Shared policy',['frozen GAT','trainable projection','Qwen LoRA'],B,22)
box(d,(440,150,760,305),'PPO rollout',['one action + response','per sequential turn'],Y,22)
box(d,(850,150,1170,305),'Score transition',['simulator reward','+ optional judge reward'],B,22)
box(d,(1260,150,1810,305),'Estimate advantages',['value head + GAE','clipped action/token objective','KL to frozen base reference'],G,21)
ar(d,(340,440),(440,230));ar(d,(760,230),(850,230));ar(d,(1170,230),(1260,230))
box(d,(440,620,760,790),'Candidate group',['four candidates by default','same learner state'],Y,22)
box(d,(850,620,1170,790),'Score each candidate',['same simulator state and seed','simulator + optional judge'],B,20)
box(d,(1260,620,1810,790),'Group-relative update',['normalize rewards in group','clipped action/token objective','KL to frozen base; no value head'],G,20)
ar(d,(340,525),(440,705));ar(d,(760,705),(850,705));ar(d,(1170,705),(1260,705))
box(d,(750,850,1480,950),'Sequential episode continuation',['one sampled candidate is committed; its updated state drives the next turn'],L,20)
ar(d,(1010,790),(1010,850))
im.save(p/'policy_paths_endsem.png')
# Re-embed the corrected diagrams into the final report.
file=Path('Endsem_Report_Adaptive_Tutoring_Raashi.docx');doc=Document(file);pictures=[x for x in doc.paragraphs if x._p.xpath('.//w:drawing')][-2:]
for para,img in zip(pictures,[p/'system_architecture_endsem.png',p/'policy_paths_endsem.png']):
 for child in list(para._p):
  if child.tag.endswith('}r'):para._p.remove(child)
 para.alignment=1;para.add_run().add_picture(str(img),width=Inches(6.2))
newfile=Path('Endsem_Report_Adaptive_Tutoring_Raashi_Final.docx');doc.save(newfile);print(newfile)



