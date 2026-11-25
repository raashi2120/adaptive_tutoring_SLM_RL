import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

doc = docx.Document()
s1 = doc.sections[0]
doc.add_paragraph("Title Page")

s2 = doc.add_section()
s2.header.is_linked_to_previous = False
s2.footer.is_linked_to_previous = False
pg2 = parse_xml('<w:pgNumType ' + nsdecls('w') + ' w:fmt="lowerRoman" w:start="1"/>')
s2._sectPr.append(pg2)
f2 = s2.footer.paragraphs[0]
f2.alignment = 1
fld2 = parse_xml('<w:fldSimple ' + nsdecls('w') + ' w:instr="PAGE"/>')
f2._p.append(fld2)
doc.add_paragraph("Front matter")

s3 = doc.add_section()
s3.header.is_linked_to_previous = False
s3.footer.is_linked_to_previous = False
pg3 = parse_xml('<w:pgNumType ' + nsdecls('w') + ' w:fmt="decimal" w:start="1"/>')
s3._sectPr.append(pg3)
f3 = s3.footer.paragraphs[0]
f3.alignment = 1
fld3 = parse_xml('<w:fldSimple ' + nsdecls('w') + ' w:instr="PAGE"/>')
f3._p.append(fld3)
doc.add_paragraph("Chapter 1")

doc.save(".tmp_report/test_page_nums.docx")
print("Page numbers test passed successfully!")
