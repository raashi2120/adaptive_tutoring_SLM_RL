import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

def create_report():
    root = Path(r"c:\Users\acer\OneDrive\Documents\major_project\adaptive_tutoring_SLM_RL")
    tmp = root / ".tmp_report"
    out_path = root / "Endsem_Report_Adaptive_Tutoring_Raashi_Final.docx"
    
    doc = docx.Document()
    
    # ---------------------------------------------------------
    # Page Setup (A4, 1-inch margins)
    # ---------------------------------------------------------
    for s in doc.sections:
        s.page_width = Inches(8.27)
        s.page_height = Inches(11.69)
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.25)
        s.right_margin = Inches(1.0)
    
    # Default Styles
    style_normal = doc.styles['Normal']
    style_normal.font.name = 'Times New Roman'
    style_normal.font.size = Pt(12)
    style_normal.font.color.rgb = RGBColor(0, 0, 0)
    style_normal.paragraph_format.line_spacing = 1.3
    style_normal.paragraph_format.space_after = Pt(6)
    style_normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Helper: Set cell borders (booktabs style)
    def style_booktabs_table(table, col_widths, alignments):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        # Iterate rows
        for row_idx, row in enumerate(table.rows):
            # prevent row split across pages
            trPr = row._tr.get_or_add_trPr()
            trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            if row_idx == 0:
                trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
                
            for col_idx, cell in enumerate(row.cells):
                cell.width = col_widths[col_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                # set padding
                tcPr = cell._tc.get_or_add_tcPr()
                tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="120" w:type="dxa"/><w:bottom w:w="120" w:type="dxa"/><w:left w:w="150" w:type="dxa"/><w:right w:w="150" w:type="dxa"/></w:tcMar>')
                tcPr.append(tcMar)
                
                # Borders
                if row_idx == 0:
                    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>')
                    # Header shading
                    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
                    tcPr.append(shd)
                elif row_idx == len(table.rows) - 1:
                    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/><w:top w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>')
                else:
                    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="none"/><w:top w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>')
                tcPr.append(tcBorders)
                
                # Text formatting
                p = cell.paragraphs[0]
                p.alignment = alignments[col_idx]
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
                for run in p.runs:
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(10)
                    if row_idx == 0:
                        run.font.bold = True

    # Helper: Add Dot Leader Tab Stop
    def add_dot_leader_tab(p, pos="8600"):
        tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:leader="dot" w:pos="{pos}"/></w:tabs>')
        p._p.get_or_add_pPr().append(tabs)

    # Helper: Add Heading 1
    def add_ch_heading(doc, text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(12)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(18)
        run.font.bold = True
        return p

    # Helper: Add Heading 2
    def add_sec_heading(doc, text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        run.font.bold = True
        return p

    # Helper: Add Heading 3
    def add_subsec_heading(doc, text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        return p

    # Helper: Add Figure
    def add_figure(doc, img_path, caption_text, width=Inches(6.0)):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=width)
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(12)
        run = p_cap.add_run(caption_text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10.5)
        run.font.italic = True
        return p_cap

    # Helper: Add Equation
    def add_equation(doc, eq_text, eq_num):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:pos="8600"/></w:tabs>')
        p._p.get_or_add_pPr().append(tabs)
        run_eq = p.add_run(eq_text)
        run_eq.font.name = 'Times New Roman'
        run_eq.font.size = Pt(11)
        run_eq.font.italic = True
        run_num = p.add_run(f"\t({eq_num})")
        run_num.font.name = 'Times New Roman'
        run_num.font.size = Pt(11)
        run_num.font.bold = True
        return p

    # =========================================================
    # SECTION 1: TITLE PAGE (No header, no footer)
    # =========================================================
    s1 = doc.sections[0]
    s1.different_first_page_header_footer = True
    
    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(24)
    p_title.paragraph_format.space_after = Pt(18)
    run_t = p_title.add_run("Adaptive Tutoring State Representation Using\nKnowledge Graphs and Reinforcement Learning")
    run_t.font.name = 'Times New Roman'
    run_t.font.size = Pt(22)
    run_t.font.bold = True

    # Subtitle
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(12)
    p_sub.paragraph_format.space_after = Pt(14)
    run_s = p_sub.add_run("Project Report Submitted in Partial Fulfilment of the Requirements for the Degree of")
    run_s.font.size = Pt(11.5)

    # Degree
    p_deg = doc.add_paragraph()
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_deg.paragraph_format.space_after = Pt(2)
    run_deg = p_deg.add_run("Bachelor of Technology")
    run_deg.font.size = Pt(14)
    run_deg.font.bold = True

    p_in = doc.add_paragraph()
    p_in.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_in.paragraph_format.space_after = Pt(2)
    run_in = p_in.add_run("in")
    run_in.font.size = Pt(12)
    run_in.font.italic = True

    p_cse = doc.add_paragraph()
    p_cse.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cse.paragraph_format.space_after = Pt(18)
    run_cse = p_cse.add_run("Computer Science and Engineering")
    run_cse.font.size = Pt(14)
    run_cse.font.bold = True

    # Submitted by
    p_subby = doc.add_paragraph()
    p_subby.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_subby.paragraph_format.space_after = Pt(4)
    run_sb = p_subby.add_run("Submitted by")
    run_sb.font.size = Pt(12)
    run_sb.font.italic = True

    p_stud = doc.add_paragraph()
    p_stud.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_stud.paragraph_format.space_after = Pt(18)
    run_st = p_stud.add_run("Name of the Student1: Raashi Sharma (Roll No. 2310110566)")
    run_st.font.size = Pt(12)
    run_st.font.bold = True

    # Supervision
    p_sup = doc.add_paragraph()
    p_sup.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sup.paragraph_format.space_after = Pt(4)
    run_sup = p_sup.add_run("Under the Supervision of")
    run_sup.font.size = Pt(13)
    run_sup.font.bold = True
    run_sup.font.italic = True

    p_prof = doc.add_paragraph()
    p_prof.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_prof.paragraph_format.space_after = Pt(2)
    run_prof = p_prof.add_run("Dr. Sonia Khetarpaul")
    run_prof.font.size = Pt(13)
    run_prof.font.bold = True

    p_desig = doc.add_paragraph()
    p_desig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_desig.paragraph_format.space_after = Pt(24)
    run_des = p_desig.add_run("Associate Professor, Department of Computer Science and Engineering")
    run_des.font.size = Pt(11.5)

    # Logo
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_after = Pt(20)
    logo_path = tmp / "snu_logo.png"
    if logo_path.exists():
        p_logo.add_run().add_picture(str(logo_path), width=Inches(2.6))

    # Bottom Dept & Univ
    p_univ = doc.add_paragraph()
    p_univ.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_univ.paragraph_format.space_after = Pt(2)
    run_u = p_univ.add_run("Shiv Nadar University, Delhi NCR")
    run_u.font.size = Pt(12)
    run_u.font.bold = True

    p_dpt = doc.add_paragraph()
    p_dpt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dpt.paragraph_format.space_after = Pt(4)
    p_dpt.add_run("Department of Computer Science and Engineering").font.size = Pt(12)

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_after = Pt(0)
    p_date.add_run("November, 2026").font.size = Pt(12)

    # =========================================================
    # SECTION 2: FRONT MATTER (Certificate, Declaration, Ack, TOC, Lists, Abstract)
    # Roman page numbering (i, ii, iii, iv, v, vi)
    # =========================================================
    s2 = doc.add_section()
    s2.header.is_linked_to_previous = False
    s2.footer.is_linked_to_previous = False
    pgNumType2 = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="lowerRoman" w:start="1"/>')
    s2._sectPr.append(pgNumType2)
    f2 = s2.footer.paragraphs[0]
    f2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld2 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    f2._p.append(fld2)

    # ---------------------------------------------------------
    # PAGE 2: CERTIFICATE
    # ---------------------------------------------------------
    # Header Table
    tbl_cert = doc.add_table(rows=1, cols=2)
    tbl_cert.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell_l = tbl_cert.cell(0, 0)
    cell_r = tbl_cert.cell(0, 1)
    cell_l.width = Inches(3.0)
    cell_r.width = Inches(3.0)
    
    # Left logo
    p_cl = cell_l.paragraphs[0]
    p_cl.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if logo_path.exists():
        p_cl.add_run().add_picture(str(logo_path), width=Inches(2.2))
        
    # Right address
    p_cr = cell_r.paragraphs[0]
    p_cr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_cr.paragraph_format.line_spacing = 1.15
    run_addr = p_cr.add_run("NH-91, Tehsil Dadri\nGautam Buddha Nagar\nUttar Pradesh - 201314, India\nTel: +91-120-7170100\n+91-120-2662002")
    run_addr.font.name = 'Times New Roman'
    run_addr.font.size = Pt(9.5)
    
    # Remove borders from cert header
    for cell in tbl_cert.rows[0].cells:
        tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/></w:tcBorders>')
        cell._tc.get_or_add_tcPr().append(tcBorders)

    p_dt = doc.add_paragraph()
    p_dt.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_dt.paragraph_format.space_before = Pt(28)
    p_dt.paragraph_format.space_after = Pt(28)
    run_dtt = p_dt.add_run("Date: 28 Nov 2026")
    run_dtt.font.size = Pt(11)
    run_dtt.font.bold = True

    p_cert_title = doc.add_paragraph()
    p_cert_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cert_title.paragraph_format.space_after = Pt(24)
    run_ct = p_cert_title.add_run("Certificate")
    run_ct.font.size = Pt(16)
    run_ct.font.bold = True

    p_cert_body = doc.add_paragraph()
    p_cert_body.paragraph_format.line_spacing = 1.5
    p_cert_body.paragraph_format.space_after = Pt(36)
    p_cert_body.add_run(
        'This is to certify that the project titled "Adaptive Tutoring State Representation Using Knowledge Graphs and Reinforcement Learning" '
        'is submitted by Raashi Sharma (Roll no. 2310110566), Computer Science and Engineering, Shiv Nadar IOE in the partial fulfilment '
        'of the requirements for the award of the degree of Bachelor of Technology in Computer Science and Engineering. This work was '
        'completed under the supervision of Dr. Sonia Khetarpaul. No part of this dissertation/report has been submitted elsewhere for award of any other degree.'
    )

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(36)
    p_sig.paragraph_format.space_after = Pt(6)
    p_sig.add_run("Signature with date:  ______________________________").font.size = Pt(11)

    p_sup_info = doc.add_paragraph()
    p_sup_info.paragraph_format.line_spacing = 1.3
    p_sup_info.add_run("Name of Supervisor: ").font.bold = True
    p_sup_info.add_run("Dr. Sonia Khetarpaul\n")
    p_sup_info.add_run("Designation: ").font.bold = True
    p_sup_info.add_run("Associate Professor\n")
    p_sup_info.add_run("Affiliation: ").font.bold = True
    p_sup_info.add_run("Shiv Nadar Institution of Eminence")

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 3: DECLARATION
    # ---------------------------------------------------------
    p_dec_title = doc.add_paragraph()
    p_dec_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dec_title.paragraph_format.space_before = Pt(24)
    p_dec_title.paragraph_format.space_after = Pt(28)
    run_dt = p_dec_title.add_run("Declaration")
    run_dt.font.size = Pt(16)
    run_dt.font.bold = True

    p_dec_body = doc.add_paragraph()
    p_dec_body.paragraph_format.line_spacing = 1.5
    p_dec_body.paragraph_format.space_after = Pt(36)
    p_dec_body.add_run(
        "I/We declare that this written submission represents my ideas in my own words and where others' ideas or words have been included, "
        "I have adequately cited and referenced the original sources. I also declare that I have adhered to all principles of academic "
        "honesty and integrity and have not misrepresented or fabricated or falsified any idea/data/fact/source in my submission. "
        "I understand that any violation of the above will be cause for disciplinary action by the University and can also evoke penal "
        "action from the sources which have thus not been properly cited or from whom proper permission has not been taken when needed."
    )

    p_dec_name = doc.add_paragraph()
    p_dec_name.paragraph_format.space_before = Pt(24)
    p_dec_name.paragraph_format.space_after = Pt(12)
    p_dec_name.add_run("Name of the Student: ").font.bold = True
    p_dec_name.add_run("RAASHI SHARMA (Roll No. 2310110566)")

    p_dec_sig = doc.add_paragraph()
    p_dec_sig.paragraph_format.space_after = Pt(6)
    p_dec_sig.add_run("Signature and Date:  ______________________________   28-11-2026").font.size = Pt(11)

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 4: ACKNOWLEDGEMENT
    # ---------------------------------------------------------
    p_ack_title = doc.add_paragraph()
    p_ack_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ack_title.paragraph_format.space_before = Pt(24)
    p_ack_title.paragraph_format.space_after = Pt(28)
    run_at = p_ack_title.add_run("Acknowledgement")
    run_at.font.size = Pt(18)
    run_at.font.bold = True

    p_ack1 = doc.add_paragraph()
    p_ack1.paragraph_format.line_spacing = 1.4
    p_ack1.paragraph_format.space_after = Pt(14)
    p_ack1.add_run(
        "I would like to express my deepest gratitude to "
    )
    r_dr = p_ack1.add_run("Dr. Sonia Khetarpaul")
    r_dr.font.bold = True
    p_ack1.add_run(
        ", Associate Professor, Department of Computer Science and Engineering, for her continuous support, expert guidance, and encouragement throughout this project. "
        "Her insightful feedback and rigorous perspectives have been instrumental in shaping the theoretical architecture and implementation of this work."
    )

    p_ack2 = doc.add_paragraph()
    p_ack2.paragraph_format.line_spacing = 1.4
    p_ack2.paragraph_format.space_after = Pt(14)
    p_ack2.add_run(
        "I am also thankful to the "
    )
    r_dept = p_ack2.add_run("Department of Computer Science and Engineering at Shiv Nadar University")
    r_dept.font.bold = True
    p_ack2.add_run(
        " for providing the necessary computational infrastructure, research resources, and an intellectually stimulating environment to carry out this project."
    )

    p_ack3 = doc.add_paragraph()
    p_ack3.paragraph_format.line_spacing = 1.4
    p_ack3.paragraph_format.space_after = Pt(24)
    p_ack3.add_run(
        "A special thanks to my family, peers, and friends for their endless support, patience, and understanding, which has been an unwavering source of strength throughout my academic journey."
    )

    p_ack_close = doc.add_paragraph()
    p_ack_close.paragraph_format.space_before = Pt(18)
    p_ack_close.add_run("Regards,\n").font.italic = True
    r_nm = p_ack_close.add_run("Raashi Sharma\n")
    r_nm.font.bold = True
    p_ack_close.add_run("Bachelor of Technology (Computer Science and Engineering)\nShiv Nadar University, Delhi NCR")

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 5: CONTENTS (Table of Contents)
    # ---------------------------------------------------------
    p_toc_title = doc.add_paragraph()
    p_toc_title.paragraph_format.space_before = Pt(12)
    p_toc_title.paragraph_format.space_after = Pt(18)
    r_toct = p_toc_title.add_run("Contents")
    r_toct.font.size = Pt(20)
    r_toct.font.bold = True

    toc_items = [
        ("List of Tables", "vi", False, 0),
        ("List of Figures", "vii", False, 0),
        ("Abstract", "viii", False, 0),
        ("1   Introduction: Background and Motivation", "1", True, 0),
        ("1.1   Background and Problem Context", "1", False, 1),
        ("1.2   Research Challenges in Adaptive Tutoring", "2", False, 1),
        ("1.3   Project Objectives and Key Contributions", "2", False, 1),
        ("1.4   Organization of the Report", "3", False, 1),
        ("2   System Architecture", "4", True, 0),
        ("2.1   Multi-Layered Architecture Overview", "4", False, 1),
        ("2.2   Core Architectural Subsystems", "5", False, 1),
        ("2.2.1   Data & Curriculum Ingestion Subsystem", "5", False, 2),
        ("2.2.2   Temporal State & Feature Engineering Subsystem", "5", False, 2),
        ("2.2.3   Graph Attention Representation Subsystem", "6", False, 2),
        ("2.2.4   Graph-Conditioned SLM Policy Subsystem", "6", False, 2),
        ("2.2.5   Simulated Environment & Pedagogical Judge Subsystem", "6", False, 2),
        ("3   Methodology", "8", True, 0),
        ("3.1   Phase 1: Knowledge Graph Ingestion and Schema Modeling", "8", False, 1),
        ("3.1.1   Neo4j Graph Schema and Relation Semantics", "8", False, 2),
        ("3.1.2   Offline Graph Validation and Integrity Checks", "10", False, 2),
        ("3.2   Phase 2: Temporal Learner-State Construction", "10", False, 1),
        ("3.2.1   Chronological Interaction Stream Processing", "10", False, 2),
        ("3.2.2   Leakage-Proof Temporal Decision Boundary", "11", False, 2),
        ("3.2.3   Local Subgraph Extraction and Structural Feature Engineering", "11", False, 2),
        ("3.3   Phase 3: Graph Attention Network (GAT) Pretraining", "12", False, 1),
        ("3.3.1   Graph Attention Formulation and Multi-Head Pooling", "12", False, 2),
        ("3.3.2   Next-Interaction Correctness Representation Objective", "13", False, 2),
        ("3.4   Phase 4: Graph-Conditioned Policy Architecture and SLM Conditioning", "13", False, 1),
        ("3.4.1   Linear State Projection Token Alignment", "13", False, 2),
        ("3.4.2   Action Space and Prompt Engineering for Qwen2.5-1.5B", "14", False, 2),
        ("4   System Implementation and Optimization Paths", "15", True, 0),
        ("4.1   Simulated Learner Environment", "15", False, 1),
        ("4.1.1   Stochastic Quiz Outcome Modeling", "15", False, 2),
        ("4.1.2   Dynamic Mastery Update and Reward Mechanism", "16", False, 2),
        ("4.2   Policy Optimization via Reinforcement Learning", "16", False, 1),
        ("4.2.1   Proximal Policy Optimization (PPO) with GAE", "18", False, 2),
        ("4.2.2   Group Relative Policy Optimization (GRPO)", "18", False, 2),
        ("4.3   Multi-Modal Pedagogical Evaluation via LLM-as-a-Judge", "18", False, 1),
        ("4.3.1   Provider-Independent Evaluation Interface", "18", False, 2),
        ("4.3.2   Multi-Dimensional Rubric Scoring and Critical Error Penalty", "19", False, 2),
        ("References", "20", True, 0)
    ]

    for title, page, is_major, level in toc_items:
        p_item = doc.add_paragraph()
        p_item.paragraph_format.line_spacing = 1.15
        p_item.paragraph_format.space_after = Pt(2)
        p_item.paragraph_format.space_before = Pt(4 if is_major else 1)
        add_dot_leader_tab(p_item)
        indent = "    " * level
        r_t = p_item.add_run(f"{indent}{title}")
        r_t.font.name = 'Times New Roman'
        r_t.font.size = Pt(11)
        if is_major:
            r_t.font.bold = True
        r_p = p_item.add_run(f"\t{page}")
        r_p.font.name = 'Times New Roman'
        r_p.font.size = Pt(11)
        if is_major:
            r_p.font.bold = True

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 6: LIST OF TABLES
    # ---------------------------------------------------------
    p_lot_title = doc.add_paragraph()
    p_lot_title.paragraph_format.space_before = Pt(12)
    p_lot_title.paragraph_format.space_after = Pt(18)
    r_lott = p_lot_title.add_run("List of Tables")
    r_lott.font.size = Pt(20)
    r_lott.font.bold = True

    tables_list = [
        ("3.1", "Curricular Knowledge Graph Schema Entities, Relationships, and Multiplicities", "9"),
        ("3.2", "16-Dimensional Node Feature Vector Specification", "11"),
        ("4.1", "Action Space Intervention Strategies and Configured Pedagogical Effects", "15"),
        ("4.2", "Reinforcement Learning Hyperparameter Configuration (PPO vs. GRPO)", "17"),
        ("4.3", "LLM Judge Pedagogical Rubric Dimensions, Scoring Criteria, and Weights", "19")
    ]

    for num, title, page in tables_list:
        p_tbl = doc.add_paragraph()
        p_tbl.paragraph_format.line_spacing = 1.15
        p_tbl.paragraph_format.space_after = Pt(3)
        add_dot_leader_tab(p_tbl)
        r_num = p_tbl.add_run(f"{num}   {title}")
        r_num.font.name = 'Times New Roman'
        r_num.font.size = Pt(11)
        r_p = p_tbl.add_run(f"\t{page}")
        r_p.font.name = 'Times New Roman'
        r_p.font.size = Pt(11)

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 7: LIST OF FIGURES
    # ---------------------------------------------------------
    p_lof_title = doc.add_paragraph()
    p_lof_title.paragraph_format.space_before = Pt(12)
    p_lof_title.paragraph_format.space_after = Pt(18)
    r_loft = p_lof_title.add_run("List of Figures")
    r_loft.font.size = Pt(20)
    r_loft.font.bold = True

    figures_list = [
        ("2.1", "System Architecture of the Adaptive Tutoring Framework", "4"),
        ("3.1", "Four-Phase End-to-End Processing Pipeline for Adaptive Tutoring", "8"),
        ("3.2", "Knowledge Graph Schema and Curriculum Entity-Relationship Model", "9"),
        ("3.3", "Leakage-Safe Temporal State Construction & Feature Engineering Pipeline", "10"),
        ("4.1", "Comparative Policy Optimization Framework (PPO with GAE vs. GRPO Group Scoring)", "17")
    ]

    for num, title, page in figures_list:
        p_fig = doc.add_paragraph()
        p_fig.paragraph_format.line_spacing = 1.15
        p_fig.paragraph_format.space_after = Pt(3)
        add_dot_leader_tab(p_fig)
        r_num = p_fig.add_run(f"{num}   {title}")
        r_num.font.name = 'Times New Roman'
        r_num.font.size = Pt(11)
        r_p = p_fig.add_run(f"\t{page}")
        r_p.font.name = 'Times New Roman'
        r_p.font.size = Pt(11)

    doc.add_page_break()

    # ---------------------------------------------------------
    # PAGE 8: ABSTRACT
    # ---------------------------------------------------------
    p_abs_title = doc.add_paragraph()
    p_abs_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_title.paragraph_format.space_before = Pt(12)
    p_abs_title.paragraph_format.space_after = Pt(20)
    r_abst = p_abs_title.add_run("Abstract")
    r_abst.font.size = Pt(18)
    r_abst.font.bold = True

    p_a1 = doc.add_paragraph()
    p_a1.add_run(
        "In modern computer science education, personalizing instructional pathways across heterogeneous student cohorts remains a fundamental challenge. "
        "Conventional intelligent tutoring systems rely either on rigid, hand-crafted cognitive rules that fail to generalize across diverse problem-solving styles, "
        "or on unconstrained large language models (LLMs) that frequently hallucinate curricular concepts, disregard prerequisite ordering, and lack temporal grounding. "
        "This project presents an integrated, neuro-symbolic adaptive tutoring framework that synergistically combines structured knowledge graphs (KGs), graph attention networks (GATs), "
        "lightweight small language models (SLMs), and policy optimization to formulate verifiable, pedagogical route recommendations for learners."
    )

    p_a2 = doc.add_paragraph()
    p_a2.add_run(
        "The proposed system establishes a rigorous four-phase pipeline. First, curriculum ontologies spanning Domain, Skill, Concept, and Problem entities along with "
        "CONTAINS, HAS_PROBLEM, and PREREQUISITE_OF dependencies are ingested from Neo4j Aura and validated for split isolation and acyclicity. Second, an innovative temporal state builder "
        "processes chronological learner interaction logs, establishing a strict decision boundary at step t that aggregates historical performance metrics into a 16-dimensional "
        "feature vector over local concept subgraphs while mathematically guaranteeing zero temporal leakage from future outcomes."
    )

    p_a3 = doc.add_paragraph()
    p_a3.add_run(
        "Third, a multi-head Graph Attention Network (GAT) is pretrained via self-supervised next-event correctness prediction to produce dense 128-dimensional structural embeddings "
        "of active concepts, which are subsequently frozen to maintain stable pedagogical representations. Fourth, a trainable linear projection layer maps the frozen graph embeddings "
        "into the token space of Qwen2.5-1.5B-Instruct, providing continuous prefix conditioning without modifying base language weights. The language model generates action-specific "
        "tutoring interventions across five discrete pedagogical modes: Quiz, Practice, Hint, Feedback, and Example."
    )

    p_a4 = doc.add_paragraph()
    p_a4.add_run(
        "To enable policy alignment in the absence of dense expert human demonstrations, the framework explores two reinforcement learning pathways within a stochastic, logistic learner "
        "environment: Proximal Policy Optimization (PPO) utilizing a learned value critic and Generalized Advantage Estimation (GAE), and Group Relative Policy Optimization (GRPO) "
        "evaluating intra-group reward baselines across candidate action completions. The environmental reward signal reflects simulated learner mastery changes, augmented by an "
        "optional frozen LLM judge (supporting Google Gemini and local Ollama deployments) that provides rubric-based reward shaping over pedagogical fit and critical correctness."
    )

    # =========================================================
    # SECTION 3: MAIN REPORT CHAPTERS (Arabic numerals 1, 2, 3...)
    # Starts at 1 on Chapter 1
    # =========================================================
    s3 = doc.add_section()
    s3.header.is_linked_to_previous = False
    s3.footer.is_linked_to_previous = False
    pgNumType3 = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="decimal" w:start="1"/>')
    s3._sectPr.append(pgNumType3)
    f3 = s3.footer.paragraphs[0]
    f3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld3 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    f3._p.append(fld3)

    # ---------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # ---------------------------------------------------------
    add_ch_heading(doc, "Chapter 1\nIntroduction: Background and Motivation")

    p = doc.add_paragraph()
    p.add_run(
        "As computational literacy becomes increasingly foundational across academic and industrial disciplines, educational institutions face unprecedented demand for "
        "high-quality, individualized instruction in computer science. In complex domains such as computer programming, learners exhibit non-linear progression curves, diverse conceptual "
        "misconceptions, and highly varying rates of skill acquisition. While one student may struggle with the algorithmic mechanics of recursive function calls, another may find syntax "
        "straightforward yet stumble on boundary condition invariants in iterative loops. Accommodating these nuanced learning trajectories requires pedagogical interventions that are "
        "precisely tailored to each student's evolving cognitive state."
    )

    p = doc.add_paragraph()
    p.add_run(
        "Historically, Computer-Aided Instruction (CAI) and Intelligent Tutoring Systems (ITS) attempted to address this challenge through rule-based expert systems and cognitive "
        "tutors. Although these frameworks provide sound pedagogical grounding, their manual construction is notoriously labor-intensive, rigid, and brittle, making it nearly impossible "
        "to adapt dynamically to open-ended student queries. With the recent renaissance in generative artificial intelligence, Large Language Models (LLMs) such as GPT-4 and Gemini have "
        "demonstrated remarkable capabilities in natural language dialogue and code synthesis. However, deploying off-the-shelf generative LLMs directly into educational settings introduces "
        "severe hazards: commercial models routinely suffer from factual hallucinations, fail to preserve strict prerequisite curriculum ordering, generate verbose answers that prematurely "
        "reveal solutions rather than scaffolding student problem-solving, and lack persistent representations of the learner's historical mastery."
    )

    add_sec_heading(doc, "1.1 Background and Problem Context")
    p = doc.add_paragraph()
    p.add_run(
        "To achieve dependable, real-time pedagogical assistance, educational AI must transition toward neuro-symbolic architectures that unite the formal structure of Knowledge Graphs (KGs) "
        "with the communicative adaptability of language models. Knowledge graphs serve as authoritative cognitive maps of a curriculum, explicitly representing academic domains, competency skills, "
        "granular concepts, and concrete programming exercises connected by semantic relationships such as containment and prerequisite dependencies. By grounding educational decisions in an explicit graph topology, "
        "an automated tutor can systematically avoid pedagogical anti-patterns, such as presenting advanced dynamic programming concepts to a student who has not yet mastered basic array traversal."
    )
    p = doc.add_paragraph()
    p.add_run(
        "Simultaneously, privacy regulations, latency constraints, and deployment costs in educational institutions make massive billion-parameter cloud models impractical for continuous classroom interaction. "
        "Small Language Models (SLMs), such as Qwen2.5-1.5B-Instruct, offer an attractive, highly efficient alternative that can run locally on standard hardware. Nonetheless, SLMs possess limited intrinsic reasoning "
        "capacity and require explicit conditioning mechanisms to perceive non-textual graph structures and pedagogical context without succumbing to catastrophic forgetting or excessive computational overhead."
    )

    add_sec_heading(doc, "1.2 Research Challenges in Adaptive Tutoring")
    p = doc.add_paragraph()
    p.add_run(
        "Designing an end-to-end adaptive tutoring framework that bridges structured knowledge graphs, temporal student interaction streams, and generative small language models involves several fundamental research challenges:"
    )

    challenges = [
        ("Temporal Lookahead Leakage: ", "In historical interaction datasets, each learner event contains outcome correctness, response latency, and updated mastery ratings. If feature extractors naively pool statistics across an entire session, features computed at step t will inadvertently encode information from future events (t+1, t+2), invalidating representation learning and causing catastrophic failure in live sequential deployment."),
        ("Scalable Curricular Graph Representation: ", "Institutional knowledge graphs frequently encompass thousands of nodes and intricate relational edges. Ingesting the entire curriculum graph into an SLM context window is computationally prohibitive and dilutes the model's focus. Extracting localized, concept-centered subgraphs while preserving directed prerequisite semantics is vital for scalable representation."),
        ("Cross-Modal Structural Alignment: ", "Knowledge graph embeddings produced by Graph Neural Networks (GNNs) exist in continuous geometric vector spaces, whereas language models operate on discrete token embedding manifolds. Aligning dense graph vectors into language model representations without expensive full-parameter fine-tuning is an open research challenge."),
        ("Absence of Demonstrative Pedagogical Labels: ", "Unlike machine translation or code generation where ground-truth pairs abound, real-world educational data rarely provides optimal pedagogical decisions. Tutors must choose whether to offer a quiz, practice exercise, hint, formative feedback, or conceptual example. Consequently, policy optimization must rely on reinforcement learning over delayed learning gains.")
    ]
    for ch_title, ch_desc in challenges:
        p_c = doc.add_paragraph()
        p_c.paragraph_format.left_indent = Inches(0.25)
        p_c.paragraph_format.space_after = Pt(4)
        run_ct = p_c.add_run(ch_title)
        run_ct.font.bold = True
        p_c.add_run(ch_desc)

    add_sec_heading(doc, "1.3 Project Objectives and Key Contributions")
    p = doc.add_paragraph()
    p.add_run(
        "This project establishes a comprehensive, leakage-proof framework for adaptive tutoring that resolves the aforementioned challenges through the following core contributions:"
    )

    contribs = [
        ("Leakage-Proof Temporal Learner State Modeling: ", "We formalize a rigorous state construction protocol that partitions sequential interaction logs at decision boundary t, extracting 16-dimensional structural, performance, and prerequisite features from past prefixes only."),
        ("Pretrained Graph Attention Network (GAT) Architecture: ", "We implement a custom multi-head GAT operating over concept-centered local subgraphs, pretrained on a self-supervised next-interaction correctness objective, and frozen to yield stable 128-dimensional concept representations."),
        ("Continuous Graph-to-SLM Projection Layer: ", "We develop a trainable linear projection that maps graph embeddings into the input embedding space of Qwen2.5-1.5B-Instruct, prepending continuous structural prefix tokens that steer pedagogical text generation."),
        ("Dual Reinforcement Learning Pathways: ", "We implement and contrast Proximal Policy Optimization (PPO) using a learned value critic with Group Relative Policy Optimization (GRPO) using candidate group baseline comparisons within a configurable stochastic learner simulator."),
        ("Multi-Modal Pedagogical LLM Judge: ", "We incorporate a provider-independent LLM-as-a-Judge module (supporting Google Gemini and local Ollama) that scores action fit and instructional quality, providing multi-dimensional reward shaping during policy optimization.")
    ]
    for c_title, c_desc in contribs:
        p_co = doc.add_paragraph()
        p_co.paragraph_format.left_indent = Inches(0.25)
        p_co.paragraph_format.space_after = Pt(4)
        run_cot = p_co.add_run(c_title)
        run_cot.font.bold = True
        p_co.add_run(c_desc)

    add_sec_heading(doc, "1.4 Organization of the Report")
    p = doc.add_paragraph()
    p.add_run(
        "The remainder of this report documents the theoretical formulation, architectural design, and implementation methodology of the proposed framework. "
        "Chapter 2 provides a detailed overview of the system architecture, decomposing the platform into five cooperating functional subsystems. "
        "Chapter 3 elaborates on the end-to-end methodology across four sequential phases: knowledge graph modeling, leakage-proof temporal state construction, graph attention representation pretraining, and graph-conditioned policy conditioning. "
        "Chapter 4 presents the system implementation, detailing the stochastic simulated learner environment, the mathematical formulation of PPO and GRPO optimization pathways, and the multi-rubric LLM judge reward shaping mechanism. "
        "In accordance with the project milestone requirements, formal literature review, empirical benchmark results, comparative discussion, and final conclusions are deferred to the subsequent final dissertation submission."
    )

    doc.add_page_break()

    # ---------------------------------------------------------
    # CHAPTER 2: SYSTEM ARCHITECTURE
    # ---------------------------------------------------------
    add_ch_heading(doc, "Chapter 2\nSystem Architecture")

    p = doc.add_paragraph()
    p.add_run(
        "Figure 2.1 illustrates the overall multi-layered system architecture of the adaptive tutoring platform. The architecture is engineered following a modular, "
        "decoupled paradigm that separates offline representation learning from online policy optimization and simulated learner interactions. This design ensures strict separation of concerns, "
        "eliminates temporal leakage, supports reproducible component testing, and allows heterogeneous modules—such as Neo4j graph databases, PyTorch graph neural networks, and HuggingFace language models—to interface seamlessly."
    )

    add_figure(doc, tmp / "fig1_system_architecture.png", 
               "Figure 2.1: System Architecture of the Adaptive Tutoring Framework", width=Inches(6.2))

    add_sec_heading(doc, "2.1 Multi-Layered Architecture Overview")
    p = doc.add_paragraph()
    p.add_run(
        "The platform architecture comprises five primary cooperating layers organized in a hierarchical, unidirectional data-flow structure:"
    )

    layers = [
        ("1. Learner Interaction & Curriculum Ingestion Layer: ", "Ingests raw, event-driven student logs and curricular knowledge representations. It interfaces with external Neo4j Aura graph databases or pre-materialized JSON snapshots to load Domain, Skill, Concept, and Problem topologies while parsing sequential interaction events."),
        ("2. Temporal Learner-State Engine: ", "Enforces strict temporal consistency across student history traces. It filters interaction records strictly up to decision boundary t, builds rolling accuracy and response time statistics, extracts local 1-hop concept subgraphs, and assembles 16-dimensional node feature matrices."),
        ("3. Graph Neural Representation Layer (GAT): ", "A multi-head Graph Attention Network that transforms structural and performance features into dense node representations. It pools the active target concept into a fixed 128-dimensional embedding vector z_t. Pretrained offline on next-event correctness, this encoder remains completely frozen during reinforcement learning."),
        ("4. Graph-Conditioned SLM Policy Layer: ", "Integrates the frozen graph representation with natural language generation using Qwen2.5-1.5B-Instruct. A trainable linear projector maps the 128-dimensional graph vector into the continuous token space of Qwen, while Low-Rank Adaptation (LoRA) enables parameter-efficient tuning of language model attention layers."),
        ("5. Simulated Learner & Pedagogical Judge Feedback Layer: ", "Provides the environment feedback loop for reinforcement learning. It couples a stochastic learner simulator that models student correctness and mastery updates with an optional frozen LLM judge that evaluates pedagogical quality, routing combined reward signals back to the policy optimizers.")
    ]
    for l_title, l_desc in layers:
        p_l = doc.add_paragraph()
        p_l.paragraph_format.left_indent = Inches(0.25)
        p_l.paragraph_format.space_after = Pt(4)
        run_lt = p_l.add_run(l_title)
        run_lt.font.bold = True
        p_l.add_run(l_desc)

    add_sec_heading(doc, "2.2 Core Architectural Subsystems")

    add_subsec_heading(doc, "2.2.1 Data & Curriculum Ingestion Subsystem")
    p = doc.add_paragraph()
    p.add_run(
        "The Data and Curriculum Ingestion subsystem establishes the factual foundation of the tutoring framework. Rather than embedding educational content into static text prompts, "
        "the subsystem models academic curricula as an explicit property graph stored within Neo4j Aura or a serialized JSON snapshot. The loader parses Domain, Skill, Concept, and Problem nodes "
        "alongside hierarchical containment edges and prerequisite dependencies. An automated schema validator inspects all entity identifiers, verifies that every referenced prerequisite concept "
        "exists within the curriculum ontology, checks that chronological interaction sequences are strictly monotonic, and enforces complete learner-level separation across train, validation, and test splits."
    )

    add_subsec_heading(doc, "2.2.2 Temporal State & Feature Engineering Subsystem")
    p = doc.add_paragraph()
    p.add_run(
        "A critical vulnerability in automated tutoring systems is the unintentional leakage of future evaluation signals into historical state representations. The Temporal State subsystem solves this by "
        "formalizing a mathematical decision boundary. Given a learner u and an interaction event at index t, the subsystem extracts only the prefix H_t = [e_1, e_2, ..., e_t]. It calculates rolling performance "
        "metrics (such as moving average accuracy over a 5-step window and normalized response times scaled by 120 seconds) strictly over this prefix. It then queries the curriculum graph to retrieve a localized, 1-hop "
        "subgraph surrounding the active concept, compiling a 16-dimensional feature vector for each local node. The target interaction e_{t+1} is strictly isolated and reserved as an evaluation label."
    )

    add_subsec_heading(doc, "2.2.3 Graph Attention Representation Subsystem")
    p = doc.add_paragraph()
    p.add_run(
        "To synthesize structural curriculum dependencies and learner proficiency into a compact mathematical representation, the Graph Attention Representation subsystem utilizes a 2-layer Graph Attention Network (GAT) "
        "equipped with 4 attention heads. Operating on the local concept subgraph, the GAT dynamically learns attention coefficients across directed prerequisite and containment edges, allowing the model to attend differentially "
        "to unmastered prerequisites versus successfully completed concepts. Current-node pooling extracts the final representation of the target concept as a 128-dimensional embedding vector z_t in R^128. "
        "Because GAT pretraining is formulated as an independent self-supervised representation task, the resulting weights are frozen during subsequent policy optimization, eliminating computational instability."
    )

    add_subsec_heading(doc, "2.2.4 Graph-Conditioned SLM Policy Subsystem")
    p = doc.add_paragraph()
    p.add_run(
        "The Graph-Conditioned SLM Policy subsystem bridges graph representations with natural language generation. Utilizing Qwen2.5-1.5B-Instruct as its backbone, the subsystem avoids fine-tuning the entire language model. "
        "Instead, a trainable linear projection layer f_theta: R^128 -> R^d_Q maps the 128-dimensional graph vector into a continuous prefix token g_t. This graph token is prepended to the text embeddings of a structured pedagogical prompt "
        "containing learner context, active skill metadata, and recent error descriptions. Qwen's language modeling head computes probability distributions over five discrete action tokens (Quiz, Practice, Hint, Feedback, Example), "
        "samples an action strategy, and autoregressively generates an instructional response tailored to the selected strategy. Low-Rank Adaptation (LoRA) adapters inserted into Qwen's attention and projection layers receive policy updates."
    )

    add_subsec_heading(doc, "2.2.5 Simulated Environment & Pedagogical Judge Subsystem")
    p = doc.add_paragraph()
    p.add_run(
        "Because collecting interactive human learner feedback during reinforcement learning is hazardous and prohibitively slow, the framework incorporates a stochastic learner simulation environment. "
        "The simulator receives the tutor's selected action a_t and response text, models the student's probability of correctly solving a subsequent concept quiz via a logistic response function, and updates the student's "
        "latent concept mastery according to an exponential gain update. The primary environmental reward is defined as the change in mastery delta m_t = m_{t+1} - m_t. To ensure instructional quality, "
        "an optional frozen LLM judge (implemented via Google Gemini 3.8 Flash or local Ollama models) independently scores the pedagogical relevance, factual accuracy, and action-alignment of the response, adding a bounded reward shaping bonus."
    )

    doc.add_page_break()

    # ---------------------------------------------------------
    # CHAPTER 3: METHODOLOGY
    # ---------------------------------------------------------
    add_ch_heading(doc, "Chapter 3\nMethodology")

    p = doc.add_paragraph()
    p.add_run(
        "The proposed adaptive tutoring system implements a comprehensive four-phase methodology that systematically transforms raw student interaction traces and curriculum ontologies "
        "into optimized pedagogical policies. Figure 3.1 depicts the sequential execution pipeline across all four phases."
    )

    add_figure(doc, tmp / "fig2_four_phase_pipeline.png", 
               "Figure 3.1: Four-Phase End-to-End Processing Pipeline for Adaptive Tutoring", width=Inches(6.0))

    add_sec_heading(doc, "3.1 Phase 1: Knowledge Graph Ingestion and Schema Modeling")
    p = doc.add_paragraph()
    p.add_run(
        "The initial phase establishes the curricular knowledge base that provides structural grounding for all downstream learning and decision-making. Curriculum data is structured as an attributed, "
        "directed property graph where vertices represent distinct educational entities and directed edges denote educational relationships."
    )

    add_subsec_heading(doc, "3.1.1 Neo4j Graph Schema and Relation Semantics")
    p = doc.add_paragraph()
    p.add_run(
        "The curriculum schema is organized across four hierarchical entity tiers, as illustrated in Figure 3.2. Domain nodes define high-level academic fields (e.g., Computer Science). "
        "Skill nodes specify major competency clusters (e.g., Iteration and Looping). Concept nodes denote fine-grained instructional units (e.g., While Loops, For-In Traversals, Loop Invariants). "
        "Finally, Problem nodes represent specific programming exercises and formative assessments. Table 3.1 details the schema entities, edge semantics, and multiplicities."
    )

    add_figure(doc, tmp / "fig3_kg_schema.png", 
               "Figure 3.2: Knowledge Graph Schema and Curriculum Entity-Relationship Model", width=Inches(5.8))

    # TABLE 3.1
    p_t1_cap = doc.add_paragraph()
    p_t1_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t1_cap.paragraph_format.space_before = Pt(8)
    p_t1_cap.paragraph_format.space_after = Pt(4)
    p_t1_cap.paragraph_format.keep_with_next = True
    r_t1c = p_t1_cap.add_run("Table 3.1: Curricular Knowledge Graph Schema Entities, Relationships, and Multiplicities")
    r_t1c.font.size = Pt(10.5)
    r_t1c.font.bold = True

    t1 = doc.add_table(rows=6, cols=4)
    t1_widths = [Inches(1.5), Inches(1.5), Inches(1.5), Inches(1.8)]
    t1_aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT]
    
    t1_data = [
        ["Source Entity", "Relationship", "Target Entity", "Pedagogical Semantic Function"],
        ["Domain", "CONTAINS", "Skill", "Hierarchical domain decomposition into competencies"],
        ["Skill", "CONTAINS", "Concept", "Competency partitioning into teachable concepts"],
        ["Concept", "PREREQUISITE_OF", "Concept", "Directed dependency DAG; prior mastery prerequisite"],
        ["Concept", "HAS_PROBLEM", "Problem", "Associates practice problems to target concepts"],
        ["Problem", "TAGGED_WITH", "Skill", "Cross-skill practice exercise tagging"]
    ]
    for r_idx, row in enumerate(t1.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.text = t1_data[r_idx][c_idx]
    style_booktabs_table(t1, t1_widths, t1_aligns)

    add_subsec_heading(doc, "3.1.2 Offline Graph Validation and Integrity Checks")
    p = doc.add_paragraph()
    p.add_run(
        "To ensure numerical stability during graph neural network training, an automated validation module performs rigorous topological audits. First, it verifies that the directed subgraph formed by "
        "PREREQUISITE_OF edges is a directed acyclic graph (DAG), ensuring that circular prerequisite dependencies do not exist. Second, it validates that all problem identifiers present in student interaction logs "
        "map to valid nodes within the graph. Third, to enable offline unit testing without requiring active cloud credentials, the module supports exporting and ingesting serialized JSON graph snapshots (artifacts/kg_snapshot.json), "
        "guaranteeing complete reproducibility across execution environments."
    )

    add_sec_heading(doc, "3.2 Phase 2: Temporal Learner-State Construction")
    p = doc.add_paragraph()
    p.add_run(
        "Phase 2 transforms discrete student interaction streams into time-aware learner state snapshots. Figure 3.3 illustrates the end-to-end state construction and feature engineering pipeline."
    )

    add_figure(doc, tmp / "fig4_temporal_state_pipeline.png", 
               "Figure 3.3: Leakage-Safe Temporal State Construction & Feature Engineering Pipeline", width=Inches(6.2))

    add_subsec_heading(doc, "3.2.1 Chronological Interaction Stream Processing")
    p = doc.add_paragraph()
    p.add_run(
        "The interaction loader ingests raw JSONL records containing student event histories. Each record specifies a unique learner ID u, an interaction ID, the targeted problem ID, "
        "associated concept ID, response correctness c_t in {0, 1}, response latency in seconds, attempt sequence number, and pre/post estimated mastery. The ingestion engine groups interactions by learner "
        "and sorts them in strictly ascending chronological order based on timestamp."
    )

    add_subsec_heading(doc, "3.2.2 Leakage-Proof Temporal Decision Boundary")
    p = doc.add_paragraph()
    p.add_run(
        "A formal temporal decision boundary is enforced at each step t. For learner u, state S_t is synthesized exclusively from the ordered history prefix H_t = [e_1, e_2, ..., e_t]. "
        "The next event e_{t+1} represents the future outcome that the model is tasked with predicting (during pretraining) or optimizing (during reinforcement learning). "
        "Under no circumstances is any metadata from e_{t+1} accessible to the state feature builder. Rolling accuracy is computed exclusively over the last k=5 observed interactions within H_t. "
        "Response time is similarly calculated from recent events and normalized by a 120-second threshold. For prerequisite concepts where the learner has had zero prior interactions, "
        "a conservative default mastery of 0.0 is assigned, accompanied by an explicit unobserved indicator flag."
    )

    add_subsec_heading(doc, "3.2.3 Local Subgraph Extraction and Structural Feature Engineering")
    p = doc.add_paragraph()
    p.add_run(
        "To provide localized context without encoding the entire curriculum graph, the system extracts an undirected 1-hop neighborhood surrounding the active concept c*. "
        "The extracted node set includes the parent Skill, all connected Problem nodes, and adjacent Concepts linked via PREREQUISITE_OF edges. Within the extracted subgraph, the original directed edge orientations "
        "are strictly preserved, and self-loops are added to all nodes to facilitate self-attention. Each node in the local subgraph is assigned a 16-dimensional numerical feature vector, as defined in Table 3.2."
    )

    # TABLE 3.2
    p_t2_cap = doc.add_paragraph()
    p_t2_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t2_cap.paragraph_format.space_before = Pt(8)
    p_t2_cap.paragraph_format.space_after = Pt(4)
    p_t2_cap.paragraph_format.keep_with_next = True
    r_t2c = p_t2_cap.add_run("Table 3.2: 16-Dimensional Node Feature Vector Specification")
    r_t2c.font.size = Pt(10.5)
    r_t2c.font.bold = True

    t2_data = [
        ["Dimension", "Feature Name", "Mathematical Definition & Description"],
        ["Dim 0–3", "One-Hot Node Type", "One-hot encoding over {Domain, Skill, Concept, Problem}"],
        ["Dim 4", "Log Incident Degree", "log(1 + degree(v)), reflecting topological curriculum centrality"],
        ["Dim 5", "Target Concept Indicator", "Binary indicator: 1.0 if node is target concept c*, else 0.0"],
        ["Dim 6", "Concept Mastery Level", "Estimated learner mastery m_t in [0, 1] (0.0 if unobserved)"],
        ["Dim 7", "Observation Flag", "Binary indicator: 1.0 if learner has attempted concept, else 0.0"],
        ["Dim 8", "Recent Rolling Accuracy", "Moving average correctness over last k=5 observed attempts"],
        ["Dim 9", "Capped Attempt Count", "min(attempts(v), 10.0) / 10.0, normalized historical exposure"],
        ["Dim 10", "Scaled Response Latency", "min(RT, 120.0) / 120.0, normalized recent response time"],
        ["Dim 11", "Mastery Learning Trend", "delta m = m_current - m_previous, clipped to [-1.0, 1.0]"],
        ["Dim 12", "Recency Decay", "exp(-lambda * delta t), temporal decay since last concept attempt"],
        ["Dim 13", "Target Problem Difficulty", "Normalized problem difficulty score in [0.0, 1.0]"],
        ["Dim 14", "Target Problem Indicator", "Binary indicator: 1.0 if node is the active problem item"],
        ["Dim 15", "Problem Attempt Number", "min(problem_attempts, 5.0) / 5.0, attempt index for problem"]
    ]
    t2 = doc.add_table(rows=len(t2_data), cols=3)
    t2_widths = [Inches(1.2), Inches(2.2), Inches(2.9)]
    t2_aligns = [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT]
    for r_idx, row in enumerate(t2.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.text = t2_data[r_idx][c_idx]
    style_booktabs_table(t2, t2_widths, t2_aligns)

    add_sec_heading(doc, "3.3 Phase 3: Graph Attention Network (GAT) Pretraining")
    p = doc.add_paragraph()
    p.add_run(
        "Phase 3 encodes the local graph tensor into a dense continuous representation using a Graph Attention Network. Rather than learning graph representations end-to-end with the language model, "
        "which introduces massive variance and gradient instability during reinforcement learning, the GAT is pretrained offline as an independent self-supervised representation model."
    )

    add_subsec_heading(doc, "3.3.1 Graph Attention Formulation and Multi-Head Pooling")
    p = doc.add_paragraph()
    p.add_run(
        "Let G = (V, E) represent the local concept subgraph with node feature matrix X in R^(N x 16). For each node i and neighbor j in N_i union {i}, the graph attention layer computes an attention coefficient e_{ij} "
        "parameterized by weight matrix W in R^(d_out x d_in) and attention vector a in R^(2 d_out):"
    )

    add_equation(doc, "e_{ij} = LeakyReLU( a^T [ W h_i || W h_j ] )", "3.1")

    p = doc.add_paragraph()
    p.add_run(
        "where || denotes vector concatenation. Attention coefficients are normalized across all incoming neighbors using the softmax function:"
    )

    add_equation(doc, "alpha_{ij} = exp(e_{ij}) / sum_{k in N_i union {i}} exp(e_{ik})", "3.2")

    p = doc.add_paragraph()
    p.add_run(
        "To stabilize learning and capture multi-faceted structural patterns, multi-head attention with K=4 independent attention mechanisms is employed. The updated node features h'_i are computed as:"
    )

    add_equation(doc, "h'_i = ||_{k=1}^K sigma( sum_{j in N_i union {i}} alpha_{ij}^k W^k h_j )", "3.3")

    p = doc.add_paragraph()
    p.add_run(
        "The architecture stacks two GAT layers with hidden dimension 32 and dropout 0.2. A current-node pooling operation extracts the node embedding corresponding to target concept c*, "
        "yielding the final learner-state representation vector z_t in R^128."
    )

    add_subsec_heading(doc, "3.3.2 Next-Interaction Correctness Representation Objective")
    p = doc.add_paragraph()
    p.add_run(
        "The GAT pretraining objective evaluates representation quality via future correctness prediction. Given learner state S_t constructed from history prefix H_t, a lightweight classification head predicts "
        "whether the learner will answer the subsequent problem at t+1 correctly: y_{t+1} in {0, 1}. Pretraining minimizes binary cross-entropy loss:"
    )

    add_equation(doc, "L_{GAT} = - [ y_{t+1} log p(y_{t+1}=1 | z_t) + (1 - y_{t+1}) log (1 - p(y_{t+1}=1 | z_t)) ]", "3.4")

    p = doc.add_paragraph()
    p.add_run(
        "Crucially, this objective trains the GAT to capture cognitive mastery and curriculum prerequisite readiness without predicting tutoring actions. Once pretrained, the model weights are saved to "
        "artifacts/gat_checkpoint.pt and strictly frozen during subsequent reinforcement learning experiments."
    )

    add_sec_heading(doc, "3.4 Phase 4: Graph-Conditioned Policy Architecture and SLM Conditioning")
    p = doc.add_paragraph()
    p.add_run(
        "Phase 4 integrates the frozen GAT representation with a generative language model to construct an adaptive tutoring policy capable of strategy selection and instructional response generation."
    )

    add_subsec_heading(doc, "3.4.1 Linear State Projection Token Alignment")
    p = doc.add_paragraph()
    p.add_run(
        "To inject the continuous graph vector z_t in R^128 into the language model without corrupting its pretrained word embedding manifold, a trainable linear projection layer f_theta is defined:"
    )

    add_equation(doc, "g_t = W_p z_t + b_p in R^(d_Q)", "3.5")

    p = doc.add_paragraph()
    p.add_run(
        "where W_p in R^(d_Q x 128) and b_p in R^(d_Q), with d_Q = 1536 denoting the token embedding dimension of Qwen2.5-1.5B-Instruct. The resulting continuous graph token g_t is prepended "
        "to the embedded token sequence of the pedagogical text prompt, serving as a structural prefix that conditions language modeling."
    )

    add_subsec_heading(doc, "3.4.2 Action Space and Prompt Engineering for Qwen2.5-1.5B")
    p = doc.add_paragraph()
    p.add_run(
        "The tutoring action space consists of five discrete instructional strategies: A = {Quiz, Practice, Hint, Feedback, Example}. The language model evaluates the unnormalized log-probabilities "
        "of these five action strings as candidate continuations immediately following the prompt prefix. A strategy a_t is sampled according to a softmax policy distribution, after which the model "
        "autoregressively generates an instructional response of up to 48 tokens. Parameter-efficient tuning is achieved via Low-Rank Adaptation (LoRA) applied to all query, key, value, output, and MLP projection matrices "
        "with rank r=8, alpha=16, and dropout 0.05."
    )

    doc.add_page_break()

    # ---------------------------------------------------------
    # CHAPTER 4: SYSTEM IMPLEMENTATION AND OPTIMIZATION
    # ---------------------------------------------------------
    add_ch_heading(doc, "Chapter 4\nSystem Implementation and Optimization Paths")

    p = doc.add_paragraph()
    p.add_run(
        "This chapter details the mathematical foundations and algorithmic implementation of the reinforcement learning tutoring environment. "
        "We elaborate on the stochastic simulated learner environment, formulate Proximal Policy Optimization (PPO) and Group Relative Policy Optimization (GRPO), "
        "and present the multi-criteria LLM judge reward shaping mechanism."
    )

    add_sec_heading(doc, "4.1 Simulated Learner Environment")
    p = doc.add_paragraph()
    p.add_run(
        "To facilitate safe, high-throughput policy optimization, the framework utilizes a simulated learner environment that models student cognitive progression in response to tutoring interventions."
    )

    add_subsec_heading(doc, "4.1.1 Stochastic Quiz Outcome Modeling")
    p = doc.add_paragraph()
    p.add_run(
        "At each turn of a tutoring episode, the tutor selects an action a_t and generates response text. The simulator models the probability that the learner correctly answers an evaluation quiz on target concept c* "
        "using a multi-factor logistic response function:"
    )

    add_equation(doc, "p(correct) = sigma( beta_m m_t + beta_e e(a_t) - beta_d d_t + b )", "4.1")

    p = doc.add_paragraph()
    p.add_run(
        "where m_t is current concept mastery, e(a_t) represents the configured pedagogical efficacy of action a_t, d_t denotes quiz difficulty (default 0.5), sigma is the standard sigmoid function, "
        "and beta_m=2.0, beta_e=1.0, beta_d=1.0, b=0.0 are logistic sensitivity parameters. The action efficacies e(a_t) are configured as specified in Table 4.1."
    )

    # TABLE 4.1
    p_t3_cap = doc.add_paragraph()
    p_t3_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t3_cap.paragraph_format.space_before = Pt(8)
    p_t3_cap.paragraph_format.space_after = Pt(4)
    p_t3_cap.paragraph_format.keep_with_next = True
    r_t3c = p_t3_cap.add_run("Table 4.1: Action Space Intervention Strategies and Configured Pedagogical Effects")
    r_t3c.font.size = Pt(10.5)
    r_t3c.font.bold = True

    t3 = doc.add_table(rows=6, cols=4)
    t3_widths = [Inches(1.2), Inches(1.1), Inches(2.2), Inches(1.8)]
    t3_aligns = [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT]
    
    t3_data = [
        ["Action Token", "Effect e(a_t)", "Pedagogical Intended Function", "Cognitive Scaffolding Role"],
        ["Quiz", "0.60", "Formative assessment question", "Diagnoses misconception & active recall"],
        ["Practice", "0.70", "Hands-on coding exercise", "Consolidates procedural knowledge"],
        ["Hint", "0.50", "Scaffolded clue / conceptual prompt", "Assists blocked learner without solving"],
        ["Feedback", "0.60", "Error analysis and guidance", "Corrects faulty mental models"],
        ["Example", "0.65", "Demonstrative code snippet", "Provides concrete implementation pattern"]
    ]
    for r_idx, row in enumerate(t3.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.text = t3_data[r_idx][c_idx]
    style_booktabs_table(t3, t3_widths, t3_aligns)

    add_subsec_heading(doc, "4.1.2 Dynamic Mastery Update and Reward Mechanism")
    p = doc.add_paragraph()
    p.add_run(
        "Upon sampling correctness c_t in {0, 1} from p(correct), the simulator updates the student's mastery level according to an exponential bounded gain function:"
    )

    add_equation(doc, "m_{t+1} = clip[ m_t + alpha * e(a_t) * g(c_t) * (1 - m_t),  0.0,  1.0 ]", "4.2")

    p = doc.add_paragraph()
    p.add_run(
        "where alpha=0.2 is the learning rate parameter, and g(c_t) defines the outcome gain: g(1) = 1.0 for a correct response, and g(0) = -0.25 for an incorrect response. "
        "The negative gain reflects misconception reinforcement following failed attempts. The base environmental reward r_t^sim is defined as the net change in mastery:"
    )

    add_equation(doc, "r_t^{sim} = m_{t+1} - m_t", "4.3")

    add_sec_heading(doc, "4.2 Policy Optimization via Reinforcement Learning")
    p = doc.add_paragraph()
    p.add_run(
        "The framework formulates pedagogical dialogue as a Markov Decision Process (MDP). To determine the optimal learning dynamics, two distinct policy optimization "
        "pathways are implemented: Proximal Policy Optimization (PPO) and Group Relative Policy Optimization (GRPO). Figure 4.1 contrasts the architectural workflows of both methods."
    )

    add_figure(doc, tmp / "fig5_ppo_grpo_architecture.png", 
               "Figure 4.1: Comparative Policy Optimization Framework (PPO with GAE vs. GRPO Group Scoring)", width=Inches(6.2))

    # TABLE 4.2
    p_t4_cap = doc.add_paragraph()
    p_t4_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t4_cap.paragraph_format.space_before = Pt(8)
    p_t4_cap.paragraph_format.space_after = Pt(4)
    p_t4_cap.paragraph_format.keep_with_next = True
    r_t4c = p_t4_cap.add_run("Table 4.2: Reinforcement Learning Hyperparameter Configuration (PPO vs. GRPO)")
    r_t4c.font.size = Pt(10.5)
    r_t4c.font.bold = True

    t4 = doc.add_table(rows=9, cols=3)
    t4_widths = [Inches(2.2), Inches(1.8), Inches(2.3)]
    t4_aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT]
    
    t4_data = [
        ["Hyperparameter", "PPO Setting", "GRPO Setting"],
        ["Base Model Backbone", "Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"],
        ["LoRA Configuration", "r=8, alpha=16, drop=0.05", "r=8, alpha=16, drop=0.05"],
        ["Learning Rate / Optimizer", "1e-5 (AdamW)", "1e-5 (AdamW)"],
        ["Discount Factor gamma", "0.99", "N/A (Group relative)"],
        ["Advantage Estimation", "GAE (lambda=0.95)", "Intra-group standard normalization"],
        ["Group Size G", "N/A (Single rollout)", "G = 4 parallel candidates"],
        ["Clipping Epsilon", "0.2", "0.2"],
        ["KL Divergence Penalty beta", "0.02 (Reference base)", "0.02 (Reference base)"]
    ]
    for r_idx, row in enumerate(t4.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.text = t4_data[r_idx][c_idx]
    style_booktabs_table(t4, t4_widths, t4_aligns)

    add_subsec_heading(doc, "4.2.1 Proximal Policy Optimization (PPO) with GAE")
    p = doc.add_paragraph()
    p.add_run(
        "PPO maintains an actor policy pi_theta and a critic value network V_phi. For transition t, the temporal difference residual delta_t is computed as:"
    )

    add_equation(doc, "delta_t = r_t + gamma V_phi(S_{t+1}) - V_phi(S_t)", "4.4")

    p = doc.add_paragraph()
    p.add_run(
        "Generalized Advantage Estimation (GAE) accumulates multi-step residuals to compute advantage estimates with variance reduction:"
    )

    add_equation(doc, "A_t^{GAE} = sum_{l=0}^infinity (gamma lambda)^l delta_{t+l}", "4.5")

    p = doc.add_paragraph()
    p.add_run(
        "The actor parameters are updated by maximizing the clipped surrogate objective:"
    )

    add_equation(doc, "L^{CLIP}(theta) = E_t [ min( rho_t(theta) A_t,  clip(rho_t(theta), 1-eps, 1+eps) A_t ) ] - beta D_{KL}(pi_theta || pi_{ref})", "4.6")

    p = doc.add_paragraph()
    p.add_run(
        "where rho_t(theta) = pi_theta(a_t | S_t) / pi_{old}(a_t | S_t) is the probability ratio, eps=0.2 is the clipping parameter, and D_{KL} penalizes divergence from the frozen base Qwen model."
    )

    add_subsec_heading(doc, "4.2.2 Group Relative Policy Optimization (GRPO)")
    p = doc.add_paragraph()
    p.add_run(
        "Unlike PPO, which requires training and maintaining an auxiliary critic network V_phi, Group Relative Policy Optimization (GRPO) estimates advantages directly by sampling "
        "a group of G=4 candidate action completions {o_1, o_2, o_3, o_4} for the identical learner state S_t. Each candidate is independently evaluated in the simulator against the same initial state and seed. "
        "The advantage for candidate i is normalized relative to the group statistics:"
    )

    add_equation(doc, "A_i^{GRPO} = ( r_i - mean(r_1, ..., r_G) ) / ( std(r_1, ..., r_G) + eps )", "4.7")

    p = doc.add_paragraph()
    p.add_run(
        "GRPO substantially decreases memory footprint by eliminating value head backpropagation, while providing highly stable, baseline-subtracted learning signals across educational interventions."
    )

    add_sec_heading(doc, "4.3 Multi-Modal Pedagogical Evaluation via LLM-as-a-Judge")
    p = doc.add_paragraph()
    p.add_run(
        "While mastery gain r_t^sim measures simulated task progression, it does not evaluate whether the generated response text is pedagogically sound, factually accurate, or appropriate for the student's level. "
        "To provide holistic alignment, the framework incorporates an LLM-as-a-Judge reward shaping mechanism."
    )

    add_subsec_heading(doc, "4.3.1 Provider-Independent Evaluation Interface")
    p = doc.add_paragraph()
    p.add_run(
        "The judge architecture implements a provider-independent interface that supports both cloud-hosted models (Google Gemini 3.8 Flash via API) and local deployments (Qwen2.5:3b via Ollama). "
        "The judge receives a minimal pedagogical prompt containing the target concept, student mastery level, selected action token, and generated response. Crucially, the simulator's future outcome c_t "
        "is withheld from the judge to prevent circular evaluation leakage."
    )

    add_subsec_heading(doc, "4.3.2 Multi-Dimensional Rubric Scoring and Critical Error Penalty")
    p = doc.add_paragraph()
    p.add_run(
        "The judge evaluates the tutoring turn against five structured dimensions detailed in Table 4.3, returning a structured JSON score card."
    )

    # TABLE 4.3
    p_t5_cap = doc.add_paragraph()
    p_t5_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t5_cap.paragraph_format.space_before = Pt(8)
    p_t5_cap.paragraph_format.space_after = Pt(4)
    p_t5_cap.paragraph_format.keep_with_next = True
    r_t5c = p_t5_cap.add_run("Table 4.3: LLM Judge Pedagogical Rubric Dimensions, Scoring Criteria, and Weights")
    r_t5c.font.size = Pt(10.5)
    r_t5c.font.bold = True

    t5 = doc.add_table(rows=6, cols=4)
    t5_widths = [Inches(1.5), Inches(1.1), Inches(2.3), Inches(1.4)]
    t5_aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER]
    
    t5_data = [
        ["Rubric Dimension", "Scale", "Evaluation Focus & Pedagogical Criteria", "Weight in Shaping"],
        ["Action Fit", "0.0 – 1.0", "Alignment between selected token (e.g. Hint) and generated text", "w_fit = 0.01"],
        ["Factual Accuracy", "0.0 – 1.0", "Technical correctness of programming syntax and explanations", "w_qual = 0.01"],
        ["Concept Relevance", "0.0 – 1.0", "Direct focus on the active target concept without distraction", "w_qual = 0.01"],
        ["Learner-Level Fit", "0.0 – 1.0", "Appropriateness of vocabulary and complexity for student mastery", "w_qual = 0.01"],
        ["Critical Error", "Boolean", "Severe hallucinations, incorrect code, or abusive responses", "p_crit = -0.05"]
    ]
    for r_idx, row in enumerate(t5.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.text = t5_data[r_idx][c_idx]
    style_booktabs_table(t5, t5_widths, t5_aligns)

    p = doc.add_paragraph()
    p.add_run(
        "The composite training reward r_t combining simulator mastery change with centered judge shaping bonuses is formalized as:"
    )

    add_equation(doc, "r_t = r_t^{sim} + w_{fit} (s_{fit} - 0.5) + w_{qual} (s_{qual} - 0.5) - p_{crit} I_{error}", "4.8")

    p = doc.add_paragraph()
    p.add_run(
        "Centering rubric scores around 0.5 ensures that average responses receive zero shaping bonus, while superior pedagogical responses receive small positive incentives (+0.01) "
        "and critical errors are severely penalized (-0.05). This formulation prevents reward hacking and aligns the language model's generative capacity with sound pedagogical practice."
    )

    doc.add_page_break()

    # ---------------------------------------------------------
    # REFERENCES
    # ---------------------------------------------------------
    add_ch_heading(doc, "References")

    references = [
        "[1] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, “Graph Attention Networks,” in Proc. 6th Int. Conf. Learn. Represent. (ICLR), 2018.",
        "[2] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” arXiv preprint arXiv:1707.06347, 2017.",
        "[3] DeepSeek-AI, “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,” arXiv preprint arXiv:2402.03300, 2024.",
        "[4] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” in Proc. 10th Int. Conf. Learn. Represent. (ICLR), 2022.",
        "[5] Qwen Team, “Qwen2.5: A Comprehensive Technical Report,” arXiv preprint arXiv:2412.15115, 2024.",
        "[6] X. Pi, Q. Liu, and Z. Yang, “Research on Adaptive Programming Tutoring System Integrating Knowledge Graph and Learner State,” IEEE Access, vol. 11, pp. 84210–84224, 2023.",
        "[7] D. Wang, Y. Zuo, F. Li, and J. Wu, “LLMs as Zero-shot Graph Learners: Alignment of GNN Representations with Language Models,” in Proc. 30th ACM SIGKDD Conf. Knowl. Discovery Data Mining, 2024.",
        "[8] S. Song et al., “Cultivating Helpful, Personalized, and Creative AI Tutors: A Framework for Pedagogical Alignment,” in Proc. 25th Int. Conf. Artif. Intell. Educ. (AIED), pp. 312–326, 2024.",
        "[9] J. Shim and U. Lee, “The Tutoring Effectiveness Index: Predicting LLM Math Tutor Quality from Formative Dialogue Signals,” in Proc. 17th Int. Conf. Educ. Data Mining (EDM), 2024.",
        "[10] Neo4j Inc., “Neo4j Graph Database Platform Documentation,” [Online]. Available: https://neo4j.com/docs/. [Accessed: 15-Oct-2026]."
    ]

    for ref in references:
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.line_spacing = 1.2
        p_ref.paragraph_format.space_after = Pt(6)
        p_ref.paragraph_format.left_indent = Inches(0.3)
        p_ref.paragraph_format.first_line_indent = Inches(-0.3)
        r_rf = p_ref.add_run(ref)
        r_rf.font.name = 'Times New Roman'
        r_rf.font.size = Pt(10.5)

    # Save to final docx
    doc.save(str(out_path))
    # Also save a copy as Adaptive_Tutoring_Endsem_Report.docx in root
    doc.save(str(root / "Adaptive_Tutoring_Endsem_Report.docx"))
    print(f"Report generated successfully at:\n  - {out_path}\n  - {root / 'Adaptive_Tutoring_Endsem_Report.docx'}")

if __name__ == '__main__':
    create_report()
