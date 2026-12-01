from local_brain.chunking import SECTION_SEP, _split_long, chunk

THAI_SENTENCE = "การติดตั้งระบบค้นหาเอกสารส่วนตัวต้องเตรียมฐานข้อมูลและโมเดลฝังเวกเตอร์ให้พร้อมก่อนเริ่มใช้งานจริง"


def test_short_doc_single_chunk_with_title_heading():
    out = chunk("สวัสดีครับ นี่คือเอกสารสั้น ๆ ที่มีเนื้อหาไม่มาก", "บันทึก", 800, 80)
    assert len(out) == 1
    assert out[0].ord == 0
    assert out[0].section == ""
    # ไม่มีหัวข้อ → ขึ้นต้นด้วยชื่อเอกสาร
    assert out[0].text.startswith("บันทึก\n")


def test_section_path_excludes_h1_equal_to_title_and_starts_with_heading():
    body = "ย่อหน้าที่มีเนื้อหายาวพอสมควร " * 5
    doc = f"# คู่มือ\n\nคำนำ {body}\n\n## บทนำ\n\n{body}\n\n### ติดตั้ง\n\n{body}\n"
    out = chunk(doc, "คู่มือ", 800, 80)
    sections = [c.section for c in out]
    assert sections == ["", "บทนำ", f"บทนำ{SECTION_SEP}ติดตั้ง"]
    assert out[0].text.startswith("คู่มือ\n")
    assert out[1].text.startswith("บทนำ\n")
    assert out[2].text.startswith("ติดตั้ง\n")
    assert "#" not in out[2].text.split("\n", 1)[0]
    assert [c.ord for c in out] == [0, 1, 2]


def test_h1_different_from_title_is_kept_in_section():
    out = chunk("# Other\n\n## Part\n\n" + "word " * 30, "My Title", 800, 10)
    assert out[0].section == f"Other{SECTION_SEP}Part"


def test_packs_small_paragraphs_within_section():
    paras = "\n\n".join(f"Paragraph number {i} has a few words in it." for i in range(10))
    out = chunk(f"## Notes\n\n{paras}", "T", 800, 20)
    assert len(out) == 1
    assert out[0].text.count("Paragraph number") == 10


def test_never_merges_across_h2_even_when_small():
    doc = "## Alpha\n\nalpha content here\n\n## Beta\n\nbeta content here"
    out = chunk(doc, "T", 800, 80)
    assert [c.section for c in out] == ["Alpha", "Beta"]
    assert "beta" not in out[0].text
    assert "alpha" not in out[1].text


def test_respects_chunk_chars_for_english():
    para = " ".join(f"Sentence {i} explains something useful about the system." for i in range(60))
    out = chunk(f"## Long\n\n{para}", "T", 300, 50)
    assert len(out) > 3
    for c in out:
        assert len(c.text) <= 300 + 60  # อาจเกินได้เฉพาะตอนรวมชิ้นท้ายที่สั้น
        assert c.text.startswith("Long\n")
    # ไม่ตัดกลางคำ: ทุกคำในผลลัพธ์ต้องเป็นคำจากต้นฉบับ
    words = set(para.split())
    for c in out:
        for w in c.text.split("\n", 1)[1].split():
            assert w in words


def test_long_thai_paragraph_without_spaces_split_on_word_boundaries():
    para = THAI_SENTENCE * 12  # ~1,100 ตัวอักษร ไม่มีช่องว่าง ไม่มีจุด
    out = chunk(f"## ติดตั้ง\n\n{para}", "คู่มือ", 300, 50)
    assert len(out) >= 4
    bodies = [c.text.split("\n", 1)[1] for c in out]
    assert "".join(bodies) == para  # ไม่มีตัวอักษรหาย/ซ้ำ
    from pythainlp.tokenize import word_tokenize

    boundaries = set()
    pos = 0
    for w in word_tokenize(para, engine="newmm"):
        pos += len(w)
        boundaries.add(pos)
    pos = 0
    for b in bodies[:-1]:
        pos += len(b)
        assert pos in boundaries, "ตัดกลางคำไทย"
    for c in out:
        assert len(c.text) <= 300 + 60


def test_thai_with_spaces_splits_at_spaces():
    para = " ".join([THAI_SENTENCE] * 10)
    pieces = _split_long(para, 250)
    assert len(pieces) > 1
    assert "".join(pieces) == para
    for p in pieces[:-1]:
        assert p.endswith(" ")  # ตัดหลังช่องว่างเสมอ


def test_code_fence_not_split_and_headings_inside_code_ignored():
    code = "```python\n# not a heading\n" + "\n".join(f"x{i} = {i}" for i in range(40)) + "\n```"
    assert 300 < len(code) < 600
    out = chunk(f"## Code\n\nintro text for the code block\n\n{code}\n\nafter", "T", 300, 10)
    joined = [c for c in out if "```python" in c.text]
    assert len(joined) == 1
    assert joined[0].text.count("```") == 2
    assert all(c.section == "Code" for c in out)


def test_huge_code_fence_split_and_refenced():
    code = "```sh\n" + "\n".join(f"echo line {i}" for i in range(200)) + "\n```"
    out = chunk(f"## Script\n\n{code}", "T", 300, 10)
    assert len(out) > 3
    for c in out:
        body = c.text.split("\n", 1)[1]
        assert body.startswith("```sh\n")
        assert body.rstrip().endswith("```")
        assert len(c.text) <= 300 + 30


def test_tiny_trailing_piece_merged_into_previous():
    para = "word " * 70 + "end."  # ~354 chars
    doc = f"## S\n\n{para}\n\nok tail"
    out = chunk(doc, "T", 360, 80)
    assert len(out) == 1 or all(len(c.text.split("\n", 1)[1]) >= 80 for c in out)
    assert out[-1].text.rstrip().endswith("ok tail")
    assert sum("ok tail" in c.text for c in out) == 1


def test_tiny_subsection_merged_with_heading_line():
    big = "เนื้อหาหลักของหัวข้อนี้ " * 10
    doc = f"## หลัก\n\n{big}\n\n### ย่อย\n\nสั้น"
    out = chunk(doc, "T", 800, 80)
    assert len(out) == 1
    assert out[0].section == "หลัก"
    assert "ย่อย\nสั้น" in out[0].text


def test_drops_punctuation_only_and_empty():
    out = chunk("## A\n\n---\n\n* * *\n\n## B\n\n...", "T", 800, 10)
    assert out == []
    assert chunk("", "T", 800, 80) == []
    assert chunk("   \n\n  ", "T", 800, 80) == []


def test_mixed_thai_english_doc_roundtrip_content():
    doc = (
        "# Local Brain\n\nระบบค้นเอกสาร local\n\n"
        "## Setup ติดตั้ง\n\nรัน `docker compose up -d` แล้วรอ seekdb พร้อม\n\n"
        "## Usage\n\nUse `local-brain search` to query. ใช้คำสั่งค้นหาได้ทั้งไทยและอังกฤษ"
    )
    out = chunk(doc, "Local Brain", 800, 10)
    assert [c.section for c in out] == ["", "Setup ติดตั้ง", "Usage"]
    assert "docker compose up -d" in out[1].text
