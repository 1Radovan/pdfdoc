"""Разбор текста вне таблиц для VLM-движка: строки и абзацы по чернилам (синтетика)."""

from __future__ import annotations

import numpy as np

from pdfdoc.ocr.grid import line_masks
from pdfdoc.ocr.paddle_page import _Seg
from pdfdoc.ocr.vlm_page import _ink_lines, _split_list_items, _text_jobs, _weighted_median

DPI = 300


def _word(img: np.ndarray, x: int, y: int, letters: int, h: int = 30, w: int = 18, step: int = 22) -> int:
    for k in range(letters):
        img[y : y + h, x + k * step : x + k * step + w] = 0
    return x + letters * step


def test_comma_and_wide_spacing_stay_in_one_line():
    # буквы вразрядку, запятая ниже строки едва касается её, дальше широкий пробел
    segs = [_Seg(200 + k * 30, 1584, 224 + k * 30, 1612) for k in range(8)]
    segs.append(_Seg(440, 1604, 450, 1621))
    segs += [_Seg(496 + k * 40, 1583, 526 + k * 40, 1612) for k in range(5)]
    lines = _ink_lines(segs)
    assert len(lines) == 1
    assert lines[0].height == 29  # запятая под строкой не увеличивает высоту строки


def test_two_lines_are_not_merged():
    segs = [_Seg(100, 100, 400, 130), _Seg(100, 145, 400, 175)]
    assert len(_ink_lines(segs)) == 2


def test_crop_keeps_dots_and_drops_neighbour_paragraph():
    img = np.full((700, 1400), 255, dtype=np.uint8)
    x = _word(img, 100, 100, 6)
    img[126:130, x + 3 : x + 7] = 0  # точка в конце слова — мельче фильтра пятен
    _word(img, x + 40, 100, 5)
    _word(img, 100, 400, 8)  # другой абзац ниже
    masks = line_masks(img, DPI)
    jobs = _text_jobs(img, masks.ink, DPI)
    assert len(jobs) == 2
    _, (x0, y0, x1, y1), crop = jobs[0]
    assert y1 < 400
    assert (crop < 128).sum() == (img[:300] < 128).sum()  # точка на месте, чужого абзаца нет


def test_lone_speck_is_not_sent_to_model():
    img = np.full((400, 800), 255, dtype=np.uint8)
    _word(img, 100, 100, 6)
    img[300:309, 600:609] = 0
    masks = line_masks(img, DPI)
    assert len(_text_jobs(img, masks.ink, DPI)) == 1


def test_list_items_split_by_model_lines():
    group = [object(), object(), object()]
    parts = _split_list_items(group, "Условия:\n1. Первое условие\n2. Второе условие")
    assert [len(g) for g, _ in parts] == [1, 1, 1]
    assert parts[2][1] == "2. Второе условие"
    # строки ответа не совпали со строками абзаца — делить не по чему
    assert len(_split_list_items(group, "1. Первое\n2. Второе")) == 1


def test_body_size_is_weighted_by_characters():
    # много коротких обрывков мелкого размера и несколько длинных строк основного текста
    pairs = [(12.0, 1)] * 30 + [(46.0, 80)] * 5
    assert _weighted_median(pairs) == 46.0
