"""OCR одной страницы-скана мультимодальной LLM (ocr_engine="vlm").

Растеризация, выравнивание перекоса, поиск сетки таблиц и сборка блоков —
общие с другими движками, поэтому координаты блоков и сетка таблиц берутся
из геометрии скана, а не из ответа модели. Модель только читает вырезки:

* каждую непустую ячейку таблицы (сетка стёрта; пустые ячейки и прочерки
  определяются по чернилам и в модель не отправляются);
* каждый абзац вне таблиц: строки находятся по чернилам (буквы, слитые
  горизонтальным расширением), в абзацы группируются как в PaddleOCR-движке.

Поворот страницы и таблицы на 90/180/270 тоже определяет модель.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pymupdf

from pdfdoc._raw import RawBlock
from pdfdoc.config import PipelineConfig
from pdfdoc.models import BlockSource, BlockType
from pdfdoc.ocr.cells import prepare_cell, regroup_thousands, unify_decimal_separators
from pdfdoc.ocr.grid import TableGrid, find_tables, line_masks
from pdfdoc.ocr.image import PixelTransform, estimate_skew, render_gray, rotate90, rotate90_image, rotate_small
from pdfdoc.ocr.page import OcrPageResult, _erase_grid, _hline_segments, _lbox
from pdfdoc.ocr.paddle_page import _crop, _dark, _Line, _paragraphs, _Seg, _tight
from pdfdoc.ocr.vlm_engine import VlmEngine, VlmResult
from pdfdoc.tables import CellData, TableData
from pdfdoc.text_utils import alnum_count, clean_line, fix_homoglyphs, join_cell_lines, starts_list_item

FAILED_CONFIDENCE = 0.0
NO_LOGPROBS_CONFIDENCE = 0.9  # сервер не отдал вероятности: уверенность неизвестна, но ответ есть


def _conf(r: VlmResult) -> float:
    if r.failed:
        return FAILED_CONFIDENCE
    c = NO_LOGPROBS_CONFIDENCE if r.confidence is None else r.confidence
    return c * 0.5 if r.truncated else c


def _text(raw: str, cfg: PipelineConfig) -> str:
    text = clean_line(join_cell_lines(raw))
    return fix_homoglyphs(text) if cfg.fix_homoglyphs else text


# ---------------------------------------------------------------- таблицы


class _TableJob:
    """Ячейки одной таблицы: что отправить в модель и что известно без неё."""

    def __init__(self, g: TableGrid, img: np.ndarray, cfg: PipelineConfig):
        self.g = g
        self.fixed: dict[int, tuple[str, Optional[float]]] = {}
        self.ask: list[tuple[int, np.ndarray]] = []
        dpi = cfg.dpi
        pad = max(2, int(dpi * 0.006))
        min_px = max(8, int((dpi / 300) ** 2 * 12))
        m = max(4, int(dpi * 0.02))
        for k, c in enumerate(g.cells):
            x0, y0, x1, y1 = g.cell_box(c)
            x0, y0 = x0 + pad, y0 + pad
            x1, y1 = max(x0 + 1, x1 - pad), max(y0 + 1, y1 - pad)
            cell = img[y0:y1, x0:x1]
            _, special, _ = prepare_cell(cell, dpi)
            if special == "empty":
                self.fixed[k] = ("", None)
                continue
            if special == "dash":
                self.fixed[k] = ("-", 0.9)
                continue
            t = _tight(_dark(cell), 0, 0, cell.shape[1], cell.shape[0], min_px)
            if t is None:
                crop = cell
            else:
                crop = _crop(img, x0 + t[0], y0 + t[1], x0 + t[2], y0 + t[3], m, (x0, y0, x1, y1))
            self.ask.append((k, cv2.copyMakeBorder(crop, m, m, m, m, cv2.BORDER_CONSTANT, value=255)))

    def build(self, results: list[VlmResult], cfg: PipelineConfig) -> TableData:
        got = dict(self.fixed)
        for (k, _), r in zip(self.ask, results):
            text = _text(r.text, cfg)
            got[k] = (text, _conf(r) if text else (0.0 if r.failed else None))
        table = TableData(n_rows=self.g.n_rows, n_cols=self.g.n_cols, structure_penalty=self.g.penalty)
        for k, c in enumerate(self.g.cells):
            text, conf = got.get(k, ("", None))
            table.cells.append(CellData(row=c.r0, col=c.c0, rowspan=c.rowspan, colspan=c.colspan, text=text,
                                        confidence=None if conf is None else round(conf, 4)))
        regroup_thousands(table.cells)
        unify_decimal_separators(table.cells)
        return table


def _turned_table(g: TableGrid, gray: np.ndarray, turn: int, cfg: PipelineConfig) -> Optional[_TableJob]:
    m = int(cfg.dpi * 0.05)
    crop = rotate90_image(gray[max(0, g.y0 - m) : g.y1 + m, max(0, g.x0 - m) : g.x1 + m], turn)
    masks = line_masks(crop, cfg.dpi)
    grids = find_tables(crop, cfg.dpi, cfg.min_table_cells, masks)
    if not grids:
        return None
    sub = max(grids, key=lambda t: (t.x1 - t.x0) * (t.y1 - t.y0))
    return _TableJob(sub, _erase_grid(crop, masks, cfg.dpi), cfg)


# ---------------------------------------------------------------- текст вне таблиц


def _ink_segments(masked: np.ndarray, ink_free: np.ndarray, dpi: int) -> list[_Seg]:
    """Слова по чернилам: буквы, слитые горизонтальным расширением, без пятен и обрывков линий."""
    ink = (_dark(masked) & (ink_free > 0)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(6, int((dpi / 300) ** 2 * 10))
    keep[0] = False
    ink = keep[labels].astype(np.uint8)
    k = max(3, int(dpi * 0.02))
    merged = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    min_h = max(4, int(dpi * 0.02))
    half = k // 2  # расширение раздвинуло рамку на k/2 с каждой стороны
    segs = []
    for i in range(1, n):
        x, y, w, h, _area = (int(v) for v in stats[i])
        if h < min_h and w < 4 * min_h:  # точка, запятая, соринка
            continue
        x0, x1 = (x + half, x + w - half) if w > 2 * half + 1 else (x, x + w)
        segs.append(_Seg(x0, y, x1, y + h))
    return segs


SMALL_MARK = 0.6  # отрезок ниже этой доли высоты строки не задаёт её высоту (точка, запятая, кратка)
LOW_MARK = 0.7  # отрезку ниже этой доли высоты строки хватает перекрыть четверть строки


@dataclass
class _InkLine(_Line):
    """Строка из отрезков по чернилам. Высота — по буквам: запятая под строкой или
    точка отдельным отрезком не должны выглядеть как скачок кегля."""

    def _body(self) -> list[_Seg]:
        top = max(s.h for s in self.segs)
        return [s for s in self.segs if s.h >= SMALL_MARK * top]

    @property
    def y0(self) -> int:
        return min(s.y0 for s in self._body())

    @property
    def y1(self) -> int:
        return max(s.y1 for s in self._body())


def _ink_lines(segs: list[_Seg]) -> list[_InkLine]:
    """Отрезки → строки. В отличие от рамок детектора, по чернилам слово может распасться
    на буквы (разрядка), а точка и запятая — стать отдельными отрезками, поэтому
    зазор меряется высотой всей строки, а мелкому знаку хватает касания строки."""
    lines: list[_InkLine] = []
    for s in sorted(segs, key=lambda s: s.x0):
        best, best_ov = None, 0.0
        for ln in lines:
            lh = ln.height
            gap = s.x0 - ln.x1
            if not -0.3 * min(s.h, lh) <= gap <= 1.5 * max(s.h, lh):
                continue
            ov = min(s.y1, ln.y1) - max(s.y0, ln.y0)
            need = 0.5 * min(s.h, lh)
            if s.h < LOW_MARK * lh:
                need = min(need, 0.25 * lh)
            if ov <= 0 or ov < need:
                continue
            if ov / s.h > best_ov:
                best, best_ov = ln, ov / s.h
        if best is None:
            lines.append(_InkLine([s]))
        else:
            best.segs.append(s)
    return sorted(lines, key=lambda ln: (ln.y0, ln.x0))


def _text_jobs(masked: np.ndarray, ink_free: np.ndarray, dpi: int):
    """Абзацы → (строки, рамка, вырезка). Из вырезки убраны чернила других абзацев:
    край соседнего, попавший в поля, модель прочитала бы как часть текста. Ничейные
    мелкие пятна остаются — это точки, запятые, кратка над «й»."""
    segs = _ink_segments(masked, ink_free, dpi)
    H, W = masked.shape[:2]
    m = max(6, int(dpi * 0.03))
    p = max(2, int(dpi * 0.008))
    groups = []
    for group in _paragraphs(_ink_lines(segs)):
        x0 = min(ln.x0 for ln in group)
        y0 = min(ln.y0 for ln in group)
        x1 = max(ln.x1 for ln in group)
        y1 = max(ln.y1 for ln in group)
        if y1 - y0 < dpi * 0.035 and x1 - x0 < dpi * 0.15:  # одиночная точка или соринка: не текст
            continue
        groups.append((group, (x0, y0, x1, y1)))
    owner = np.zeros((H, W), dtype=np.int32)
    for j, (group, _) in enumerate(groups, 1):
        for ln in group:
            for s in ln.segs:
                owner[max(0, s.y0 - p) : s.y1 + p, max(0, s.x0 - p) : s.x1 + p] = j
    jobs = []
    for j, (group, (x0, y0, x1, y1)) in enumerate(groups, 1):
        cx0, cx1 = max(0, x0 - m), min(W, x1 + m)
        cy0 = max(0, min(s.y0 for ln in group for s in ln.segs) - m)
        cy1 = min(H, max(s.y1 for ln in group for s in ln.segs) + m)
        crop = masked[cy0:cy1, cx0:cx1].copy()
        own = owner[cy0:cy1, cx0:cx1]
        crop[(own != 0) & (own != j)] = 255
        jobs.append((group, (x0, y0, x1, y1), crop))
    return jobs


def _weighted_median(pairs: list[tuple[float, int]]) -> float:
    """Кегль основного текста: медиана высот строк с весом по числу символов. По чернилам
    находятся и обрывки печатей и подписей — их много, но символов в них мало."""
    pairs = sorted(pairs)
    half = sum(w for _, w in pairs) / 2
    acc = 0
    for h, w in pairs:
        acc += w
        if acc >= half:
            return h
    return pairs[-1][0]


def _split_list_items(group: list[_Line], raw: str) -> list[tuple[list[_Line], str]]:
    """Абзац по чернилам → пункты списка. До чтения текста строк нет, поэтому пункт
    списка виден только в ответе модели; делим, если её строки совпали со строками абзаца."""
    rows = [r for r in raw.splitlines() if r.strip()]
    if len(group) < 2 or len(rows) != len(group):
        return [(group, raw)]
    parts, start = [], 0
    for i in range(1, len(rows)):
        if starts_list_item(rows[i].strip()):
            parts.append((group[start:i], "\n".join(rows[start:i])))
            start = i
    parts.append((group[start:], "\n".join(rows[start:])))
    return parts


# ---------------------------------------------------------------- страница


def ocr_page_vlm(page: pymupdf.Page, cfg: PipelineConfig, engine: VlmEngine) -> OcrPageResult:
    engine.ensure()
    res = OcrPageResult()
    pno = page.number + 1
    dpi = cfg.dpi
    gray = render_gray(page, dpi)
    tr = PixelTransform(dpi, page.rect.width, page.rect.height)

    if cfg.detect_orientation:
        rot = engine.orientation(gray)
        res.orientation = rot
        if rot:
            gray = rotate90(gray, rot, tr)
            res.warnings.append(f"page {pno}: scan rotated by {rot}° (orientation fixed)")
        elif rot is None:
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

    # таблицы: поворот внутри страницы, затем вырезки ячеек
    cells_img = _erase_grid(gray, masks, dpi) if grids else gray
    table_jobs: list[tuple[TableGrid, _TableJob]] = []
    for g in grids:
        job = None
        if cfg.detect_orientation and (g.x1 - g.x0) * (g.y1 - g.y0) < 0.5 * gray.shape[0] * gray.shape[1]:
            turn = engine.orientation(cells_img[g.y0 : g.y1 + 1, g.x0 : g.x1 + 1]) or 0
            if turn:
                job = _turned_table(g, gray, turn, cfg)
                if job is not None:
                    res.warnings.append(f"page {pno}: table rotated by {turn}° on the page (orientation fixed)")
        table_jobs.append((g, job or _TableJob(g, cells_img, cfg)))

    # текст вне таблиц
    masked = gray.copy()
    h_free = masks.h.copy()
    ink_free = masks.ink.copy()
    margin = max(3, int(dpi * 0.01))
    for g in grids:
        sl = np.s_[max(0, g.y0 - margin) : g.y1 + margin, max(0, g.x0 - margin) : g.x1 + margin]
        masked[sl] = 255
        h_free[sl] = 0
        ink_free[sl] = 0
    text_jobs = _text_jobs(masked, ink_free, dpi) if float(ink_free.mean()) / 255.0 >= 0.0005 else []

    # все запросы страницы — одной параллельной пачкой
    items = [(img, "cell") for _, job in table_jobs for _, img in job.ask]
    items += [(crop, "text") for _, _, crop in text_jobs]
    results = engine.read(items)
    failed = sum(r.failed for r in results)
    if failed:
        res.warnings.append(f"page {pno}: VLM did not answer for {failed} of {len(results)} fragments")

    pos = 0
    for g, job in table_jobs:
        table = job.build(results[pos : pos + len(job.ask)], cfg)
        pos += len(job.ask)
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

    hsegs = _hline_segments(h_free, dpi, masked.shape[1])
    line_heights: list[tuple[float, int]] = []  # (высота строки, символов в ней)
    for (paragraph, _, _), r in zip(text_jobs, results[pos:]):
        for group, raw in _split_list_items(paragraph, r.text):
            x0, y0 = min(ln.x0 for ln in group), min(ln.y0 for ln in group)
            x1, y1 = max(ln.x1 for ln in group), max(ln.y1 for ln in group)
            text = _text(raw, cfg)
            if alnum_count(text) == 0 and "___" not in text:
                continue
            lh = statistics.median(ln.height for ln in group)
            per_line = max(1, len(text) // len(group))
            line_heights.extend((ln.height, per_line) for ln in group)
            near = any(
                sy1 >= y0 - lh and sy0 <= y1 + lh * 0.8 and sx1 >= x0 - 3 * lh and sx0 <= x1 + 3 * lh
                for sx0, sy0, sx1, sy1 in hsegs
            )
            res.blocks.append(
                RawBlock(
                    bbox=tr.to_points(x0, y0, x1, y1),
                    layout_bbox=_lbox(x0, y0, x1, y1, scale),
                    source=BlockSource.OCR,
                    confidence=round(_conf(r), 3),
                    text=text,
                    font_size=round(lh * scale, 2),
                    n_lines=max(len(group), text.count("\n") + 1),
                    near_hline=near,
                )
            )
    if line_heights:
        res.body_size = round(_weighted_median(line_heights) * scale, 2)
    return res
