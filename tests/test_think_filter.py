from local_brain.ollama import ThinkFilter


def run(pieces: list[str]) -> str:
    f = ThinkFilter()
    return "".join(f.feed(p) for p in pieces) + f.flush()


def test_plain_text_passes_through():
    assert run(["สวัสดี ", "ครับ [1]"]) == "สวัสดี ครับ [1]"


def test_closed_think_block_removed_even_when_split_across_pieces():
    assert run(["<thi", "nk>คิดอยู่ ", "นาน</th", "ink>\n\nคำตอบ [1]"]) == "คำตอบ [1]"


def test_unclosed_think_keeps_the_rest_as_answer():
    # Chinda + /no_think: "<think>\n\n" แล้วตามด้วยคำตอบเลย ไม่มีแท็กปิด
    assert run(["<think>\n\n", "ไทยมี 6 ภาค"]) == "ไทยมี 6 ภาค"


def test_leading_whitespace_stripped_only_at_start():
    assert run(["\n\n", "ก", "\n", "ข"]) == "ก\nข"
