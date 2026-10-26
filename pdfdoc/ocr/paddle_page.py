"""OCR одной страницы-скана движком PaddleOCR (ocr_engine="paddle").

Растеризация, поворот на 90°, выравнивание перекоса, поиск сетки таблиц и
сборка блоков — общие с Tesseract-версией (ocr/page.py). Отличается чтение:

* строки находит детектор PP-OCR на странице со стёртой сеткой, рамка строки
  разрезается по границам ячеек (детектор может склеить соседние ячейки,
  между которыми стёрта линия);
* ячейка без найденных строк проверяется по чернилам: пусто / прочерк /
  распознать всю ячейку;
* вертикальный текст в шапке таблицы читается в повороте на ±90°;
* строки вне таблиц группируются в абзацы по геометрии (Tesseract делал это
  сам, PP-OCR отдаёт только строки).
"""

from __future__ import annotations

import logging
import re
import statistics
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pymupdf

from pdfdoc._raw import RawBlock
from pdfdoc.config import PipelineConfig
from pdfdoc.models import BlockSource, BlockType
from pdfdoc.ocr.cells import (
    fix_bar_ones,
    prepare_cell,
    regroup_thousands,
    unify_decimal_separators,
)
from pdfdoc.ocr.grid import TableGrid, find_tables, line_masks
from pdfdoc.ocr.image import PixelTransform, estimate_skew, render_gray, rotate90, rotate90_image, rotate_small
from pdfdoc.ocr.page import OcrPageResult, _erase_grid, _hline_segments, _lbox
from pdfdoc.ocr.paddle_engine import DetBox, PaddleEngine, RecResult, is_russian_context, load_lexicon
from pdfdoc.tables import CellData, TableData
from pdfdoc.text_utils import (
    alnum_count,
    clean_line,
    fix_case_noise,
    fix_homoglyphs,
    fix_number_separators,
    fix_ocr_confusions,
    fix_spacing,
    is_numeric_like,
    join_cell_lines,
    starts_list_item,
)

log = logging.getLogger("pdfdoc")

READ_MIN_SCORE = 0.5  # строки ниже этой уверенности не считаются «прочитанными» при выборе поворота


@dataclass
class _Seg:
    x0: int
    y0: int
    x1: int
    y1: int
    text: str = ""
    score: float = 0.0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def w(self) -> int:
        return self.x1 - self.x0


def _dark(img: np.ndarray) -> np.ndarray:
    """Маска чернил по глобальному порогу (фон − 40, но не светлее Otsu)."""
    bg = float(np.median(img))
    otsu, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img <= min(otsu, bg - 40)


def _tight(dark: np.ndarray, x0: int, y0: int, x1: int, y1: int, min_px: int) -> Optional[tuple[int, int, int, int]]:
    sub = dark[y0:y1, x0:x1]
    if sub.size == 0 or int(sub.sum()) < min_px:
        return None
    rows = np.nonzero(sub.any(axis=1))[0]
    cols = np.nonzero(sub.any(axis=0))[0]
    return x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1


def _crop(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, m: int, lim: tuple[int, int, int, int]) -> np.ndarray:
    lx0, ly0, lx1, ly1 = lim
    return img[max(ly0, y0 - m) : min(ly1, y1 + m), max(lx0, x0 - m) : min(lx1, x1 + m)]


def _reading_score(img: np.ndarray, engine: PaddleEngine) -> float:
    """Сколько уверенно прочитанного текста (уверенность × буквы) на изображении."""
    boxes = engine.detect(img)
    crops = [img[b.y0 : b.y1, b.x0 : b.x1] for b in boxes]
    total = 0.0
    for r in engine.recognize(crops):
        n = sum(c.isalnum() for c in r.text)
        if n >= 3 and r.score >= READ_MIN_SCORE:
            total += r.score * n
    return total


def _orientation(img: np.ndarray, engine: PaddleEngine, min_conf: float) -> tuple[Optional[int], bool]:
    """(поворот по часовой | None, под сомнением). Неуверенный поворот сверяется пробным чтением."""
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    res = engine.orientation(small)
    if not res:
        return None, False
    rot, conf = res
    if rot == 0:
        return 0, False
    if conf >= min_conf:
        return rot, False
    as_is = _reading_score(small, engine)
    turned = _reading_score(rotate90_image(small, rot), engine)
    if turned > 1.5 * as_is and turned > 0:
        return rot, False
    if as_is > 1.5 * turned and as_is > 0:
        return 0, False
    return None, True


# ---------------------------------------------------------------- таблицы


def _vertical(s: _Seg, typical_h: float) -> bool:
    return s.h >= 2.5 * s.w and s.h >= 2.5 * typical_h


def _read_segments(
    img: np.ndarray, segs: list[_Seg], lims: list[tuple[int, int, int, int]], engine: PaddleEngine
) -> list[RecResult]:
    """Распознать отрезки; вертикальные — ещё и в повороте на ±90°, берётся лучший вариант."""
    hs = [s.h for s in segs if s.h < 2 * s.w] or [s.h for s in segs] or [1]
    typical = float(statistics.median(hs))
    crops, owners = [], []
    for i, (s, lim) in enumerate(zip(segs, lims)):
        m = max(4, int(min(s.h, s.w if _vertical(s, typical) else s.h) * 0.25))
        c = _crop(img, s.x0, s.y0, s.x1, s.y1, m, lim)
        crops.append(c)
        owners.append(i)
        if _vertical(s, typical):
            for k in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                crops.append(cv2.rotate(c, k))
                owners.append(i)
    recs = engine.recognize(crops)
    best: dict[int, RecResult] = {}
    for i, r in zip(owners, recs):
        cur = best.get(i)
        if cur is None or (r.text and r.score * len(r.text) ** 0.5 > cur.score * max(1, len(cur.text)) ** 0.5):
            best[i] = r
    return [best[i] for i in range(len(segs))]


def _join_cell(segs: list[tuple[_Seg, str, float]]) -> tuple[str, Optional[float]]:
    """Отрезки ячейки → текст: строки сверху вниз, в строке слева направо."""
    if not segs:
        return "", None
    rows: list[list[tuple[_Seg, str, float]]] = []
    for item in sorted(segs, key=lambda t: (t[0].y0 + t[0].y1) / 2):
        s = item[0]
        if rows:
            last = rows[-1]
            ly0 = min(t[0].y0 for t in last)
            ly1 = max(t[0].y1 for t in last)
            if min(s.y1, ly1) - max(s.y0, ly0) >= 0.5 * min(s.h, ly1 - ly0):
                last.append(item)
                continue
        rows.append([item])
    lines = [" ".join(t[1] for t in sorted(r, key=lambda t: t[0].x0) if t[1]) for r in rows]
    text = clean_line(join_cell_lines("\n".join(ln for ln in lines if ln)))
    chars = sum(len(t[1]) for t in segs if t[1])
    conf = sum(t[2] * len(t[1]) for t in segs if t[1]) / chars if chars else None
    return text, conf


_INNER_UPPER_RE = re.compile(r"[А-Яа-яЁё]*[а-яё][А-ЯЁ][А-Яа-яЁё]*")
_QUOTED_RE = re.compile(r"«[^«»]*»|\"[^\"]*\"|“[^”]*”")


def _lex_case(text: str, known) -> str:
    """«ВолгогрАд» → «Волгоград»: прописная после строчной — шум, если слово
    в нижнем регистре есть в словаре («кДоговору» остаётся). Названия в
    кавычках («ТехноПарк») не трогаются."""

    def _fix(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4:
            return w
        cand = w[0] + w[1:].lower()
        return cand if known(cand.lower()) else w

    out, pos = [], 0
    for q in _QUOTED_RE.finditer(text):
        out.append(_INNER_UPPER_RE.sub(_fix, text[pos : q.start()]))
        out.append(q.group(0))
        pos = q.end()
    out.append(_INNER_UPPER_RE.sub(_fix, text[pos:]))
    return "".join(out)


# общеупотребительные аббревиатуры деловых документов: у их букв строчная и
# прописная часто различаются только размером («гост», «ндс»)
_ABBR = {"гост", "инн", "кпп", "огрн", "огрнип", "бик", "ндс", "ооо", "оао", "зао", "пао", "рф",
         "окпо", "оквэд", "октмо", "окато", "упд", "ктру", "окпд"}
_ABBR_RE = re.compile(r"(?<![А-Яа-яЁё0-9])[А-Яа-яЁё0-9]{2,6}(?![А-Яа-яЁё0-9])")
_DIGIT2CYR = {"6": "б", "5": "б", "3": "з", "0": "о", "4": "ч"}
_LEGAL_RE = [
    (re.compile(r"(?<![\w.])[0OО]{3}(?=\s*[«\"“])"), "ООО"),
    (re.compile(r"(?<![\w.])[0OО]А[0OО](?=\s*[«\"“])"), "ОАО"),
    (re.compile(r"(?<![\w.])[З3]А[0OО](?=\s*[«\"“])"), "ЗАО"),
    (re.compile(r"(?<![\w.])ПА[0OО](?=\s*[«\"“])"), "ПАО"),
    (re.compile(r"(?<![\w.])А[0OО](?=\s*[«\"“])"), "АО"),
]
_TWIN_LETTERS = "ABCEHKMOPTXYaceopxy"
_DIGIT_WORD_RE = re.compile(
    rf"(?<![\w])(?=[63045]*[А-Яа-яЁё{_TWIN_LETTERS}])(?=[А-Яа-яЁё{_TWIN_LETTERS}]*[63045])"
    rf"[А-Яа-яЁё{_TWIN_LETTERS}63045]{{3,}}(?![\w])"
)
_DIGIT_WORD_TR = str.maketrans({**_DIGIT2CYR, **dict(zip(_TWIN_LETTERS, "АВСЕНКМОРТХУасеорху"))})


def _fix_abbr(text: str) -> str:
    """«гост», «ндс», «ИНн», «6ИК» → «ГОСТ», «НДС», «ИНН», «БИК»; «000 «Ромашка»» → «ООО «Ромашка»»."""
    for rx, rep in _LEGAL_RE:
        text = rx.sub(rep, text)

    def _fix(m: re.Match) -> str:
        w = m.group(0)
        if sum(ch.isalpha() for ch in w) < 2:  # «000» в числах — не «ООО»
            return w
        low = "".join(_DIGIT2CYR.get(ch, ch) for ch in w).lower()
        return low.upper() if low in _ABBR else w

    return _ABBR_RE.sub(_fix, text)


def _lex_digits(text: str, known) -> str:
    """«6е3» → «без», «3аказ» → «заказ»: цифры 6/5/3/0/4 в слове из русских букв
    (или их латинских двойников), если замена даёт словарное слово
    (коды вроде «Ст3», «2ГП» не трогаются)."""

    def _fix(m: re.Match) -> str:
        w = m.group(0)
        cand = w.translate(_DIGIT_WORD_TR)
        if w[0].isdigit() and len(w) > 1 and w[1].isupper():
            cand = cand[0].upper() + cand[1:]
        return cand if known(cand.lower()) else w

    return _DIGIT_WORD_RE.sub(_fix, text)


def _fix_text(text: str, russian: bool, use_lexicon: bool) -> str:
    text = fix_homoglyphs(text, whole_words=russian)
    text = fix_spacing(fix_case_noise(fix_ocr_confusions(text)))
    if not russian:
        return text
    text = _fix_abbr(text)
    lex = load_lexicon() if use_lexicon else None
    return _lex_case(_lex_digits(text, lex), lex) if lex is not None else text


_NUMBER_NOISE_RE = re.compile(r"[.,·'`‘’\s]*(-?\d[\d ]*[.,]\d{1,2})[.,·'`‘’\s]*")
_GROUP_NOISE_RE = re.compile(r"(?<=\d)[:;'`’](?=\d{3}(?:\D|$))")
_UNITS = {"шт", "кг", "г", "т", "м", "мм", "см", "км", "л", "м2", "м3", "м²", "м³", "компл", "к-т",
          "кт", "упак", "уп", "пог.м", "п.м", "ед", "рул", "лист", "пара", "час", "ч", "сут", "мес"}


def _postprocess_cell(text: str, homoglyphs: bool, russian: bool, use_lexicon: bool) -> str:
    if not text:
        return text
    m = _NUMBER_NOISE_RE.fullmatch(_GROUP_NOISE_RE.sub(" ", text))
    if m:
        text = m.group(1)  # «.12 345,00», «678,90.», «12:345,60» — соринки у суммы
    if is_numeric_like(text):
        text = fix_number_separators(text)
        return _fix_abbr(text) if russian and homoglyphs else text
    if homoglyphs:
        text = _fix_text(text, russian, use_lexicon)
        # «ШТ.», «кГ» — у ш/т/г строчная и прописная различаются только размером
        bare = text.rstrip(".")
        if russian and bare.lower() in _UNITS and (bare.isupper() or not bare[1:].islower()):
            text = text.lower()
    return text


def _ocr_table(
    g: TableGrid, img: np.ndarray, boxes: list[DetBox], engine: PaddleEngine, cfg: PipelineConfig
) -> TableData:
    dpi = cfg.dpi
    pad = max(2, int(dpi * 0.006))
    min_px = max(8, int((dpi / 300) ** 2 * 12))
    dark = _dark(img[g.y0 : g.y1 + 1, g.x0 : g.x1 + 1])
    ox, oy = g.x0, g.y0

    cells = []
    for c in g.cells:
        x0, y0, x1, y1 = g.cell_box(c)
        cells.append((x0 + pad, y0 + pad, max(x0 + pad + 1, x1 - pad), max(y0 + pad + 1, y1 - pad)))
    carr = np.array(cells, dtype=np.int64).reshape(-1, 4)

    segs: list[_Seg] = []
    seg_cell: list[int] = []
    lims: list[tuple[int, int, int, int]] = []
    for b in boxes:
        # строка вне таблицы
        if min(b.x1, g.x1) - max(b.x0, g.x0) < 0.5 * b.w or min(b.y1, g.y1) - max(b.y0, g.y0) < 0.5 * b.h:
            continue
        ix0 = np.maximum(carr[:, 0], b.x0)
        iy0 = np.maximum(carr[:, 1], b.y0)
        ix1 = np.minimum(carr[:, 2], b.x1)
        iy1 = np.minimum(carr[:, 3], b.y1)
        for k in np.nonzero((ix1 > ix0) & (iy1 > iy0))[0]:
            t = _tight(dark, int(ix0[k]) - ox, int(iy0[k]) - oy, int(ix1[k]) - ox, int(iy1[k]) - oy, min_px)
            if t is None:
                continue
            segs.append(_Seg(t[0] + ox, t[1] + oy, t[2] + ox, t[3] + oy))
            seg_cell.append(int(k))
            lims.append(tuple(int(v) for v in carr[k]))

    recs = _read_segments(img, segs, lims, engine) if segs else []

    # ячейки, где детектор ничего не нашёл: пусто, прочерк или прочитать целиком
    has = set(seg_cell)
    fallback: dict[int, str] = {}
    fb_idx, fb_crops = [], []
    for k, (x0, y0, x1, y1) in enumerate(cells):
        if k in has:
            continue
        prep, special, _ = prepare_cell(img[y0:y1, x0:x1], dpi)
        if special == "empty":
            continue
        if special == "dash":
            fallback[k] = "-"
            continue
        fb_idx.append(k)
        fb_crops.append(prep)
    fb_recs = dict(zip(fb_idx, engine.recognize(fb_crops)))

    raw_texts = [r.text for r in recs] + [r.text for r in fb_recs.values()]
    ru_ctx = is_russian_context(raw_texts)
    russian = cfg.paddle_script_decoding and ru_ctx
    per_cell: dict[int, list[tuple[_Seg, str, float]]] = {}
    for s, k, r in zip(segs, seg_cell, recs):
        text, score = r.resolved(russian)
        per_cell.setdefault(k, []).append((s, text, score))

    table = TableData(n_rows=g.n_rows, n_cols=g.n_cols, structure_penalty=g.penalty)
    for k, c in enumerate(g.cells):
        if k in per_cell:
            text, conf = _join_cell(per_cell[k])
            if not text:
                conf = 0.0
        elif k in fallback:
            text, conf = fallback[k], 0.9
        elif k in fb_recs:
            text, conf = fb_recs[k].resolved(russian)
            text = clean_line(text)
            conf = conf if text else 0.0
        else:
            text, conf = "", None
        text = _postprocess_cell(text, cfg.fix_homoglyphs, ru_ctx, cfg.paddle_lexicon)
        table.cells.append(CellData(row=c.r0, col=c.c0, rowspan=c.rowspan, colspan=c.colspan, text=text,
                                    confidence=None if conf is None else round(conf, 4)))
    fix_bar_ones(table.cells)
    regroup_thousands(table.cells)
    unify_decimal_separators(table.cells)
    return table


def _table_turn(g: TableGrid, cells_img: np.ndarray, engine: PaddleEngine) -> int:
    """Поворот таблицы относительно страницы: классификатор + обязательная проверка чтением."""
    crop = cells_img[g.y0 : g.y1 + 1, g.x0 : g.x1 + 1]
    rot, _ = _orientation(crop, engine, min_conf=float("inf"))
    return rot or 0


def _ocr_turned_table(
    g: TableGrid, gray: np.ndarray, turn: int, engine: PaddleEngine, cfg: PipelineConfig
) -> Optional[TableData]:
    m = int(cfg.dpi * 0.05)
    crop = gray[max(0, g.y0 - m) : g.y1 + m, max(0, g.x0 - m) : g.x1 + m]
    crop = rotate90_image(crop, turn)
    masks = line_masks(crop, cfg.dpi)
    grids = find_tables(crop, cfg.dpi, cfg.min_table_cells, masks)
    if not grids:
        return None
    sub = max(grids, key=lambda t: (t.x1 - t.x0) * (t.y1 - t.y0))
    erased = _erase_grid(crop, masks, cfg.dpi)
    return _ocr_table(sub, erased, engine.detect(erased), engine, cfg)


# ---------------------------------------------------------------- текст вне таблиц


@dataclass
class _Line:
    segs: list[_Seg]

    @property
    def x0(self) -> int:
        return min(s.x0 for s in self.segs)

    @property
    def y0(self) -> int:
        return min(s.y0 for s in self.segs)

    @property
    def x1(self) -> int:
        return max(s.x1 for s in self.segs)

    @property
    def y1(self) -> int:
        return max(s.y1 for s in self.segs)

    @property
    def height(self) -> float:
        return float(self.y1 - self.y0)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in sorted(self.segs, key=lambda s: s.x0) if s.text)


def _lines(segs: list[_Seg]) -> list[_Line]:
    """Отрезки одной строки, стоящие рядом, — одна строка; далеко разнесённые — разные."""
    lines: list[_Line] = []
    for s in sorted(segs, key=lambda s: s.x0):
        for ln in lines:
            last = max(ln.segs, key=lambda t: t.x1)
            h = min(s.h, last.h)
            ov = min(s.y1, last.y1) - max(s.y0, last.y0)
            gap = s.x0 - last.x1
            if ov >= 0.5 * h and -0.3 * h <= gap <= 1.5 * max(s.h, last.h):
                ln.segs.append(s)
                break
        else:
            lines.append(_Line([s]))
    return sorted(lines, key=lambda ln: (ln.y0, ln.x0))


def _paragraphs(lines: list[_Line]) -> list[list[_Line]]:
    """Строки → абзацы: соседние по вертикали, перекрываются по горизонтали, одной высоты.

    Новый абзац — при скачке высоты, большом зазоре, пункте списка или красной
    строке после полной строки.
    """
    paras: list[list[_Line]] = []
    for ln in lines:
        cand, best = None, None
        for p in paras:
            last = p[-1]
            if min(ln.x1, last.x1) - max(ln.x0, last.x0) <= 0:
                continue
            gap = ln.y0 - last.y1
            if gap < -0.5 * min(ln.height, last.height):
                continue
            if best is None or gap < best:
                cand, best = p, gap
        if cand is not None and best is not None:
            last = cand[-1]
            h, ph = ln.height, last.height
            px0 = min(x.x0 for x in cand)
            px1 = max(x.x1 for x in cand)
            indent = ln.x0 - px0 > 1.5 * h and last.x1 >= px1 - 2 * h and len(cand) >= 1 and last.x0 - px0 < 0.5 * h
            if (abs(h - ph) / max(h, ph, 1) <= 0.3 and best <= 1.0 * max(h, ph)
                    and not starts_list_item(ln.text) and not indent):
                cand.append(ln)
                continue
        paras.append([ln])
    return paras


def _text_blocks(
    masked: np.ndarray, ink_free: np.ndarray, h_free: np.ndarray, engine: PaddleEngine,
    cfg: PipelineConfig, tr: PixelTransform, scale: float, res: OcrPageResult,
) -> None:
    dpi = cfg.dpi
    boxes = engine.detect(masked)
    if not boxes:
        return
    dark = _dark(masked) & (ink_free > 0)
    min_px = max(8, int((dpi / 300) ** 2 * 12))
    segs, crops = [], []
    full = (0, 0, masked.shape[1], masked.shape[0])
    for b in boxes:
        t = _tight(dark, b.x0, b.y0, b.x1, b.y1, min_px)
        if t is None:
            continue
        segs.append(_Seg(*t))
        crops.append(_crop(masked, b.x0, b.y0, b.x1, b.y1, 2, full))
    recs = engine.recognize(crops)
    ru_ctx = is_russian_context([r.text for r in recs])
    russian = cfg.paddle_script_decoding and ru_ctx
    for s, r in zip(segs, recs):
        s.text, s.score = r.resolved(russian)
        s.text = clean_line(s.text)
    segs = [s for s in segs if s.text]

    hsegs = _hline_segments(h_free, dpi, masked.shape[1])
    line_heights: list[float] = []
    for group in _paragraphs(_lines(segs)):
        text = join_cell_lines("\n".join(clean_line(ln.text) for ln in group))
        if cfg.fix_homoglyphs:
            text = _fix_text(text, ru_ctx, cfg.paddle_lexicon)
        all_segs = [s for ln in group for s in ln.segs]
        chars = sum(len(s.text) for s in all_segs)
        conf = sum(s.score * len(s.text) for s in all_segs) / chars if chars else 0.0
        if alnum_count(text) == 0 and "___" not in text:
            continue
        if conf < 0.3 and alnum_count(text) < 4:
            continue
        x0 = min(ln.x0 for ln in group)
        y0 = min(ln.y0 for ln in group)
        x1 = max(ln.x1 for ln in group)
        y1 = max(ln.y1 for ln in group)
        lh = statistics.median(ln.height for ln in group)
        line_heights.extend(ln.height for ln in group)
        near = any(
            sy1 >= y0 - lh and sy0 <= y1 + lh * 0.8 and sx1 >= x0 - 3 * lh and sx0 <= x1 + 3 * lh
            for sx0, sy0, sx1, sy1 in hsegs
        )
        res.blocks.append(
            RawBlock(
                bbox=tr.to_points(x0, y0, x1, y1),
                layout_bbox=_lbox(x0, y0, x1, y1, scale),
                source=BlockSource.OCR,
                confidence=round(conf, 3),
                text=text,
                font_size=round(lh * scale, 2),
                n_lines=len(group),
                near_hline=near,
            )
        )
    if line_heights:
        res.body_size = round(statistics.median(line_heights) * scale, 2)


# ---------------------------------------------------------------- страница


def ocr_page_paddle(page: pymupdf.Page, cfg: PipelineConfig, engine: PaddleEngine) -> OcrPageResult:
    engine.ensure()
    res = OcrPageResult()
    pno = page.number + 1
    dpi = cfg.dpi
    gray = render_gray(page, dpi)
    tr = PixelTransform(dpi, page.rect.width, page.rect.height)

    if cfg.detect_orientation:
        rot, doubtful = _orientation(gray, engine, cfg.paddle_orientation_min_conf)
        res.orientation = rot
        if rot:
            gray = rotate90(gray, rot, tr)
            res.warnings.append(f"page {pno}: scan rotated by {rot}° (orientation fixed)")
        elif doubtful:
            res.warnings.append(f"page {pno}: scan orientation is uncertain, page processed as is")
    if cfg.deskew:
        angle = estimate_skew(gray, dpi, cfg.max_skew_deg)
        gray = rotate_small(gray, angle, tr)
        res.skew_angle = angle

    scale = 72.0 / dpi
    res.layout_height = round(gray.shape[0] * scale, 2)
    res.layout_width = round(gray.shape[1] * scale, 2)
    masks = line_masks(gray, dpi)
    grids = find_tables(gray, dpi, cfg.min_table_cells, masks) if cfg.detect_tables else []

    # ---------------------------------------------------------------- таблицы
    if grids:
        cells_img = _erase_grid(gray, masks, dpi)
        cell_boxes = engine.detect(cells_img)
    for g in grids:
        turn = 0
        if cfg.detect_orientation and (g.x1 - g.x0) * (g.y1 - g.y0) < 0.5 * gray.shape[0] * gray.shape[1]:
            turn = _table_turn(g, cells_img, engine)
        table = _ocr_turned_table(g, gray, turn, engine, cfg) if turn else None
        if table is not None:
            res.warnings.append(f"page {pno}: table rotated by {turn}° on the page (orientation fixed)")
        else:
            table = _ocr_table(g, cells_img, cell_boxes, engine, cfg)
        if not any(c.text for c in table.cells):
            continue
        res.blocks.append(
            RawBlock(
                bbox=tr.to_points(g.x0, g.y0, g.x1, g.y1),
                layout_bbox=_lbox(g.x0, g.y0, g.x1, g.y1, scale),
                source=BlockSource.TABLE_OCR,
                confidence=round(table.confidence() or 0.0, 3),
                type=BlockType.TABLE,
                table=table,
            )
        )
    # ---------------------------------------------------------------- текст вне таблиц
    masked = gray.copy()
    h_free = masks.h.copy()
    ink_free = masks.ink.copy()
    margin = max(3, int(dpi * 0.01))
    for g in grids:
        sl = np.s_[max(0, g.y0 - margin) : g.y1 + margin, max(0, g.x0 - margin) : g.x1 + margin]
        masked[sl] = 255
        h_free[sl] = 0
        ink_free[sl] = 0
    if float(ink_free.mean()) / 255.0 < 0.0005:
        return res
    _text_blocks(masked, ink_free, h_free, engine, cfg, tr, scale, res)
    return res
