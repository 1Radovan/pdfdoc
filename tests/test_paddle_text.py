"""Постобработка текста для движка PaddleOCR. Сам paddle для этих тестов не нужен."""

from __future__ import annotations

from pdfdoc.ocr.cells import normalize_table_numbers
from pdfdoc.ocr.paddle_engine import is_russian_context
from pdfdoc.ocr.paddle_page import _fix_abbr, _lex_digits
from pdfdoc.tables import CellData
from pdfdoc.text_utils import fix_case_noise, fix_homoglyphs, fix_spacing


def test_fix_spacing():
    assert fix_spacing("№º 5") == "№ 5"
    assert fix_spacing("Цена(руб.)") == "Цена (руб.)"
    assert fix_spacing("шт,кг") == "шт, кг"
    assert fix_spacing("поставка«Альфа»и") == "поставка «Альфа» и"
    assert fix_spacing("1,5 кг") == "1,5 кг"


def test_fix_case_noise():
    assert fix_case_noise("ПОставка") == "Поставка"
    assert fix_case_noise("длиНа") == "длина"
    assert fix_case_noise("ТехноПарк") == "ТехноПарк"
    assert fix_case_noise("кДоговору") == "кДоговору"
    assert fix_case_noise("мощность 100 кВт") == "мощность 100 кВт"
    assert fix_case_noise("ИТОГО") == "ИТОГО"


def test_homoglyphs_whole_words():
    assert fix_homoglyphs("Hacoc", whole_words=True) == "Насос"
    assert fix_homoglyphs("π/π", whole_words=True) == "п/п"
    assert fix_homoglyphs("Hacoc ISO 9001", whole_words=True) == "Hacoc ISO 9001"
    assert fix_homoglyphs("PDF", whole_words=True) == "PDF"
    # без whole_words (путь Tesseract) поведение прежнее
    assert fix_homoglyphs("Hacoc") == "Hacoc"
    assert fix_homoglyphs("Cтанoк") == "Станок"


def test_russian_context():
    assert is_russian_context("Поставка товара по договору поставки")
    assert not is_russian_context("Delivery of goods")


def test_fix_abbr():
    assert _fix_abbr("гост 2590") == "ГОСТ 2590"
    assert _fix_abbr("ИНн 123") == "ИНН 123"
    assert _fix_abbr("6ИК") == "БИК"
    assert _fix_abbr("000 «Ромашка»") == "ООО «Ромашка»"
    assert _fix_abbr("1 000 шт") == "1 000 шт"
    assert _fix_abbr("ндсный") == "ндсный"


def test_lex_digits_only_known_words():
    known = {"без", "заказ"}.__contains__
    assert _lex_digits("Сумма 6e3 НДС, 3аказ", known) == "Сумма без НДС, заказ"
    assert _lex_digits("Ст3, 2ГП, А100", known) == "Ст3, 2ГП, А100"


def _col(texts):
    return [CellData(row=i, col=0, text=t) for i, t in enumerate(texts)]


def test_normalize_table_numbers_document_majority():
    a = _col(["1 200,50", "2 000,00", "3 450,10", "150,25", "1 100,00", "4 800,40", "7 300,00"])
    b = _col(["2300.10", "12,30"])
    assert normalize_table_numbers([a, b]) == 2  # разделитель и группировка в одной ячейке
    assert b[0].text == "2 300,10"
    assert [c.text for c in a] == ["1 200,50", "2 000,00", "3 450,10", "150,25", "1 100,00", "4 800,40", "7 300,00"]


def test_normalize_table_numbers_needs_clear_majority():
    a = _col(["1200,50", "2 000,00", "3450.10", "150.25", "1100,00", "4 800.40"])
    before = [c.text for c in a]
    assert normalize_table_numbers([a]) == 0
    assert [c.text for c in a] == before
