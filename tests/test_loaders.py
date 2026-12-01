import pytest

from local_brain.loaders import UnsupportedFile, load


def test_markdown_front_matter_wikilinks_comments(tmp_path):
    p = tmp_path / "note.md"
    p.write_text(
        "---\ntitle: \"บันทึกการประชุม\"\ntags: [a, b]\n---\n"
        "# หัวข้อแรก\n\n"
        "ดู [[โน้ตอื่น]] และ [[folder/เป้าหมาย|ชื่อแสดง]] กับ [[หน้า#หัวข้อ]]\n"
        "<!-- ซ่อน\nหลายบรรทัด -->\n"
        "![[รูป.png]]ข้อความหลังรูป\n",
        encoding="utf-8",
    )
    doc = load(p)
    assert doc.kind == "md"
    assert doc.title == "บันทึกการประชุม"
    assert "title:" not in doc.text and "tags" not in doc.text
    assert "ดู โน้ตอื่น และ ชื่อแสดง กับ หน้า" in doc.text
    assert "[[" not in doc.text
    assert "ซ่อน" not in doc.text and "<!--" not in doc.text
    assert "รูป.png" not in doc.text
    assert "ข้อความหลังรูป" in doc.text


def test_comments_kept_inside_code_fence_and_in_txt(tmp_path):
    md = tmp_path / "code.md"
    md.write_text(
        "ก่อน <!-- ซ่อน --> หลัง %%ลับ%% จบ\n\n"
        "```html\n<!-- คงไว้ในโค้ด -->\nprintf('%%d %%s')\n[[ไม่แปลง]]\n```\n\n"
        "ท้าย <!-- ซ่อนอีก -->",
        encoding="utf-8",
    )
    text = load(md).text
    assert "ซ่อน" not in text and "ลับ" not in text
    assert "ก่อน  หลัง  จบ" in text
    assert "<!-- คงไว้ในโค้ด -->" in text
    assert "printf('%%d %%s')" in text
    assert "[[ไม่แปลง]]" in text

    txt = tmp_path / "plain.txt"
    txt.write_text("ส่วนลด 100%% ถึง 50%% และ <!-- ไม่ใช่ comment -->", encoding="utf-8")
    assert load(txt).text == "ส่วนลด 100%% ถึง 50%% และ <!-- ไม่ใช่ comment -->"


def test_markdown_title_from_h1_then_stem(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("```\n# not title\n```\n\n# ชื่อจริง\n\nbody", encoding="utf-8")
    assert load(a).title == "ชื่อจริง"
    b = tmp_path / "ไม่มีหัวข้อ.txt"
    b.write_text("แค่ข้อความ", encoding="utf-8")
    d = load(b)
    assert d.title == "ไม่มีหัวข้อ" and d.kind == "txt"


def test_bom_and_cp874(tmp_path):
    a = tmp_path / "bom.md"
    a.write_bytes("\ufeff# ทดสอบ BOM\n\nเนื้อหา".encode())
    assert load(a).title == "ทดสอบ BOM"
    b = tmp_path / "old.txt"
    b.write_bytes("ภาษาไทยแบบเก่า".encode("cp874"))
    assert load(b).text == "ภาษาไทยแบบเก่า"


def test_docx_headings_and_tables(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("รายงานประจำเดือน", level=1)
    d.add_paragraph("ย่อหน้าแรกของรายงาน")
    d.add_heading("ยอดขาย", level=2)
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "สินค้า"
    t.cell(0, 1).text = "จำนวน"
    t.cell(1, 0).text = "ทุเรียน"
    t.cell(1, 1).text = "12"
    d.add_heading("Detail", level=3)
    d.add_paragraph("English paragraph.")
    p = tmp_path / "report.docx"
    d.save(p)

    doc = load(p)
    assert doc.kind == "docx"
    assert doc.title == "รายงานประจำเดือน"
    lines = doc.text.split("\n")
    assert "# รายงานประจำเดือน" in lines
    assert "## ยอดขาย" in lines
    assert "### Detail" in lines
    assert "สินค้า | จำนวน" in lines
    assert "ทุเรียน | 12" in lines
    assert doc.text.index("## ยอดขาย") < doc.text.index("ทุเรียน | 12") < doc.text.index("### Detail")


def test_pdf_text_and_scanned(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    p = tmp_path / "doc.pdf"
    pdf = pymupdf.open()
    for i in range(2):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page {i + 1} talks about vector search and hybrid ranking.")
    pdf.save(p)
    pdf.close()
    doc = load(p)
    assert doc.kind == "pdf"
    assert doc.title == "doc"
    assert "Page 1 talks about vector search" in doc.text
    assert "Page 2" in doc.text
    assert "\n\n" in doc.text

    blank = tmp_path / "scan.pdf"
    pdf = pymupdf.open()
    for _ in range(3):
        pdf.new_page()  # ไม่มีข้อความ = เหมือน PDF สแกน
    pdf.save(blank)
    pdf.close()
    assert load(blank).text == ""


def test_unsupported(tmp_path):
    p = tmp_path / "x.xlsx"
    p.write_bytes(b"")
    with pytest.raises(UnsupportedFile):
        load(p)
