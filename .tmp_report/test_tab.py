import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

doc = docx.Document()
p = doc.add_paragraph()
tabs = parse_xml('<w:tabs ' + nsdecls('w') + '><w:tab w:val="right" w:leader="dot" w:pos="8800"/></w:tabs>')
p._p.get_or_add_pPr().append(tabs)
p.add_run('1.1 Background and Motivation')
p.add_run('\t1')
doc.save('.tmp_report/test_tab.docx')
print('Tab stop test passed successfully!')
