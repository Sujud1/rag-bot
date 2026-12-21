from rag.pdf_loader import Page, clean_text, load_pdf


def test_math_italic_letters_become_plain():
    # U+1D45B is MATHEMATICAL ITALIC SMALL N, common in math PDFs
    assert clean_text("\U0001d45b sets") == "n sets"


def test_ligature_is_split():
    assert clean_text("\ufb01nite") == "finite"  # 'fi' ligature


def test_whitespace_is_collapsed():
    assert clean_text("  a   b \t c  \n\n\n\n d  ") == "a b c\n\nd"


def test_load_sample_pdf_keeps_page_numbers():
    pages = load_pdf("data/sample.pdf")
    assert pages, "sample.pdf should contain extractable text"
    assert pages[0] == Page(pages[0].text, 1, "sample.pdf")
    assert [p.page_num for p in pages] == sorted(p.page_num for p in pages)
