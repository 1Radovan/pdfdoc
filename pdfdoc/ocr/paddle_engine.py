"""Обёртка над PaddleOCR: детекция строк, распознавание строк, поворот страницы.

Модели создаются при первом обращении (импорт paddle — несколько секунд) и
живут, пока жив объект. Вызовы предикторов сериализуются блокировкой: один
экземпляр модели не рассчитан на параллельные вызовы из потоков.
"""

from __future__ import annotations

import functools
import itertools
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from pdfdoc.config import PipelineConfig
from pdfdoc.errors import PaddleNotAvailableError
from pdfdoc.text_utils import GREEK_TWINS

log = logging.getLogger("pdfdoc")

# paddlex при импорте проверяет доступность хостингов моделей — лишние секунды
# и сетевые запросы, когда модели уже в кэше
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

_RUS_LETTERS = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя")
# латинские и греческие буквы, начертанием совпадающие с кириллическими
_TWINS = set("ABCEHKMOPTXYaceopxy" + GREEK_TWINS)
# e-mail, URL, домен — латиница по существу, кириллицей не заменяется
_ADDRESS_RE = re.compile(r"@|://|www\.|[A-Za-z0-9]\.[A-Za-z]{2,}")


def _is_foreign_letter(ch: str) -> bool:
    """Буква не из русского алфавита (латиница, греческий, і/ї/є/ў, буквы с диакритикой)."""
    return ch.isalpha() and ch not in _RUS_LETTERS


@dataclass
class DetBox:
    """Рамка строки в пикселях изображения (ось-параллельная) и уверенность детектора."""

    x0: int
    y0: int
    x1: int
    y1: int
    score: float

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def foreign_letters(text: str) -> int:
    return sum(1 for ch in text if _is_foreign_letter(ch))


def _untwinned(text: str) -> int:
    """Нерусские буквы, у которых нет кириллического двойника (их не исправить заменой)."""
    return sum(1 for ch in text if _is_foreign_letter(ch) and ch not in _TWINS)


def _weighted(items: list[tuple[str, float]]) -> float:
    n = sum(len(t) for t, _ in items)
    return sum(len(t) * s for t, s in items) / n if n else 0.0


def _collapse(seg: np.ndarray) -> np.ndarray:
    """CTC-свёртка индексов кадров слова: без повторов и пустого символа."""
    if not len(seg):
        return seg
    keep = np.ones(len(seg), dtype=bool)
    keep[1:] = seg[1:] != seg[:-1]
    return seg[keep & (seg != 0)]


class RecResult:
    """Результат распознавания строки: обычный и «русский» вариант декодирования."""

    __slots__ = ("text", "score", "_alt", "second", "parts", "top2", "lexicon")

    def __init__(self, text: str, score: float, alt: Optional[tuple] = None):
        self.text = text
        self.score = score
        self._alt = alt  # (idx, prob, idx_rus, prob_rus, chars, foreign, rus_ok, twin) | None
        self.second: Optional["RecResult"] = None  # та же строка второй моделью
        # (кадры, p1, второй символ кадра, p2, алфавит) — для исправления по словарю
        self.top2: Optional[tuple] = None
        self.lexicon = None  # функция «слово есть в словаре» или None
        # длинная строка, прочитанная кусками: [(кусок, разделитель перед ним)]
        self.parts: Optional[list[tuple["RecResult", str]]] = None

    @classmethod
    def joined(cls, parts: list[tuple["RecResult", str]]) -> "RecResult":
        r = cls("".join(sep + p.text for p, sep in parts).strip(), _weighted([(p.text, p.score) for p, _ in parts]))
        r.parts = parts
        return r

    def resolved(self, russian: bool) -> tuple[str, float]:
        """Текст с учётом алфавита документа; в русском документе из двух моделей
        берётся вариант с меньшим числом нерусских букв без кириллического
        двойника (двойники исправляются потом), при равенстве — уверенней."""
        if self.parts is not None:
            res = [(sep, *p.resolved(russian)) for p, sep in self.parts]
            return "".join(sep + t for sep, t, _ in res).strip(), _weighted([(t, s) for _, t, s in res])
        text, score = self._resolved(russian)
        src: RecResult = self
        if russian and self.second is not None and not _ADDRESS_RE.search(self.text):
            t2, s2 = self.second._resolved(russian)
            f1, f2 = _untwinned(text), _untwinned(t2)
            if t2 and (f2 < f1 or (f2 == f1 and s2 > score)):
                text, score, src = t2, s2, self.second
        if russian and self.lexicon is not None and src.top2 is not None and text == src.text:
            text = _lexicon_fix(src.top2, self.lexicon)
        return text, score

    def _resolved(self, russian: bool) -> tuple[str, float]:
        """В слове, где есть и кириллица, и «чужие» буквы, чужие заменяются лучшей
        кириллической буквой того же кадра. Слово целиком из чужих букв
        заменяется, только если документ русский и кириллический вариант (или «№»
        вместо «N») не сильно менее вероятен (ISO, LLC, PDF остаются латиницей).
        """
        if self._alt is None:
            return self.text, self.score
        idx, prob, idx_r, prob_r, chars, foreign, rus, twin = self._alt
        n = len(idx)
        space = chars.index(" ") if " " in chars else -1
        # слова — отрезки кадров между пробелами
        bounds: list[tuple[int, int]] = []
        start = 0
        for t in range(n + 1):
            if t == n or idx[t] == space:
                if t > start:
                    bounds.append((start, t))
                start = t + 1
        hybrid = idx.copy()
        hprob = prob.copy()
        for a, b in bounds:
            seg = idx[a:b]
            f = foreign[seg]
            if not f.any():
                continue
            mixed = bool(rus[seg].any())
            ff = np.nonzero(f)[0] + a
            if not mixed:
                if not russian:
                    continue
                letters = _collapse(seg)
                if _ADDRESS_RE.search("".join(chars[k] for k in letters)):
                    continue
                short_twinned = len(letters) <= 3 and 2 * int(twin[letters].sum()) >= len(letters)
                ratio = float(prob_r[ff].mean()) / max(float(prob[ff].mean()), 1e-6)
                if ratio < (0.03 if short_twinned else 0.3):
                    continue
            hybrid[ff] = idx_r[ff]
            hprob[ff] = prob_r[ff]
        keep = np.ones(n, dtype=bool)
        keep[1:] = hybrid[1:] != hybrid[:-1]
        keep &= hybrid != 0
        text = "".join(chars[i] for i in hybrid[keep])
        score = float(hprob[keep].mean()) if keep.any() else 0.0
        return text, score


class _ScriptDecoder:
    """Замена CTC-декодера paddlex: тот же результат + запоминает кадры каждой
    строки (для пробелов по изображению) и вероятности кадров строк, где
    встретились нерусские буквы (для RecResult.resolved)."""

    def __init__(self, orig):
        self.orig = orig
        self.chars: list[str] = list(orig.character)
        self.space = self.chars.index(" ") if " " in self.chars else -1
        self.foreign = np.array([i > 0 and _is_foreign_letter(c) for i, c in enumerate(self.chars)])
        self.rus = np.array([c in _RUS_LETTERS or c == "№" for c in self.chars])
        self.twin = np.array([c in _TWINS for c in self.chars])
        self.frames: list[np.ndarray] = []
        self.top2: list[tuple] = []
        self.extras: list[Optional[tuple]] = []

    def clear(self) -> None:
        self.frames.clear()
        self.top2.clear()
        self.extras.clear()

    def text(self, idx: np.ndarray) -> str:
        return "".join(self.chars[k] for k in _collapse(idx)).strip()

    def __call__(self, pred, return_word_box=False, **kwargs):
        texts, scores = self.orig(pred, return_word_box=return_word_box, **kwargs)
        probs = np.array(pred[0])
        idx_all = probs.argmax(axis=-1)
        part = np.argpartition(probs, -2, axis=-1)[..., -2:]
        for b in range(probs.shape[0]):
            idx = idx_all[b]
            self.frames.append(idx)
            pb = probs[b]
            cand = part[b]
            second = np.where(cand[:, 0] == idx, cand[:, 1], cand[:, 0])
            rows = np.arange(len(idx))
            self.top2.append((pb[rows, idx], second, pb[rows, second]))
            if not self.foreign[idx].any():
                self.extras.append(None)
                continue
            p = probs[b]
            pm = np.where(self.rus[None, :], p, -1.0)
            self.extras.append(
                (idx, p.max(axis=-1), pm.argmax(axis=-1), pm.max(axis=-1),
                 self.chars, self.foreign, self.rus, self.twin)
            )
        return texts, scores


# высота входа и шаг кадра распознавателя PP-OCRv5; шире REC_MAX_W paddlex сжимает строку
REC_H, REC_MAX_W = 48, 3200
_NO_SPACE_BEFORE = set(",.;:!?)]»%")
_NO_SPACE_AFTER = set("([«")
_DASHES = set("-‐–—/\\")


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _blank_runs(img: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """Промежутки без чернил между первым и последним столбцом с чернилами
    [(x0, x1)) и высота строчных букв (x-height) строки."""
    g = _gray(img)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g < min(thr, 200)
    prof = dark.sum(axis=1)
    rows = np.nonzero(prof)[0]
    ink_h = int(rows[-1] - rows[0] + 1) if len(rows) else g.shape[0]
    # строки пикселей, где чернил много, — корпус строчных букв (без выносных и скобок)
    x_h = max(int((prof > 0.3 * prof.max()).sum()) if len(rows) else 0, int(0.3 * ink_h), 1)
    cols = dark.sum(axis=0) > 0
    xs = np.nonzero(cols)[0]
    if len(xs) < 2:
        return [], x_h
    inner = cols[xs[0] : xs[-1] + 1]
    runs, x = [], 0
    while x < len(inner):
        if not inner[x]:
            s = x
            while x < len(inner) and not inner[x]:
                x += 1
            runs.append((int(xs[0] + s), int(xs[0] + x)))
        else:
            x += 1
    return runs, x_h


def _coverage(boxes: list[DetBox], dark: np.ndarray) -> float:
    """Доля тёмных пикселей изображения внутри рамок строк."""
    m = np.zeros(dark.shape, dtype=bool)
    for b in boxes:
        m[b.y0 : b.y1, b.x0 : b.x1] = True
    total = int(dark.sum())
    return float((dark & m).sum()) / total if total else 1.0


def _resized_w(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    return min(REC_MAX_W, int(np.ceil(REC_H * w / h)))


def _space_frames(idx: np.ndarray, img: np.ndarray, stride: float, chars: list[str], space: int) -> list[int]:
    """Кадры, перед которыми вставить пробел, потерянный распознавателем: между
    соседними символами на изображении есть промежуток шириной с межсловный.
    Порог — от высоты строчных букв и промежутков между буквами этой строки
    (и от пробелов, которые модель в ней поставила). Внутри чисел и у знаков
    препинания пробел не вставляется."""
    if space < 0:
        return []
    gaps, x_h = _blank_runs(img)
    if not gaps:
        return []
    px = stride * img.shape[1] / _resized_w(img)  # пикселей вырезки на кадр
    runs = []  # (символ, первый кадр, последний кадр)
    t, n = 0, len(idx)
    while t < n:
        j = t
        while j + 1 < n and idx[j + 1] == idx[t]:
            j += 1
        if idx[t] != 0:
            runs.append((int(idx[t]), t, j))
        t = j + 1
    centre = [((a + b + 1) / 2) * px for _, a, b in runs]

    def gap_between(xa: float, xb: float) -> Optional[tuple[int, int]]:
        best = None
        for g0, g1 in gaps:
            if xa < (g0 + g1) / 2 < xb and (best is None or g1 - g0 > best[1] - best[0]):
                best = (g0, g1)
        return best

    known = []
    for q, (k, _, _) in enumerate(runs):
        if k == space and 0 < q < len(runs) - 1:
            g = gap_between(centre[q - 1], centre[q + 1])
            if g:
                known.append(g[1] - g[0])
    letter_gap = float(np.median([g1 - g0 for g0, g1 in gaps]))
    thr = max(0.45 * x_h, 1.8 * letter_gap)
    if len(known) >= 2:
        thr = float(np.clip(0.6 * np.median(known), max(0.35 * x_h, 1.5 * letter_gap), thr))

    sym = [chars[k] for k, _, _ in runs]
    out = []
    for q in range(len(runs) - 1):
        (ka, _, ta1), (kb, tb0, _) = runs[q], runs[q + 1]
        if space in (ka, kb):
            continue
        a, b = sym[q], sym[q + 1]
        need = thr
        if a.isdigit() and b.isdigit():
            # узкий пробел между тысячами суммы: справа до запятой — группы по 3 цифры
            # (целые — ИНН, КПП, номера — не группируются)
            right = 0
            while q + 1 + right < len(sym) and sym[q + 1 + right].isdigit():
                right += 1
            end = q + 1 + right
            # и целые суммы до 7 цифр («1 234»); длинные целые (ИНН, КПП, ОГРН) и
            # коды с точками («123456.001») не группируются
            left = 0
            while q - left >= 0 and sym[q - left].isdigit():
                left += 1
            frac = 0
            while end + 1 + frac < len(sym) and sym[end + 1 + frac].isdigit():
                frac += 1
            if right % 3:
                continue
            if end < len(sym) and sym[end] in ".,":
                if not 1 <= frac <= 2:
                    continue
            elif left + right > 7 or end < len(sym) and sym[end] != " " \
                    or q - left >= 0 and sym[q - left] not in " (":
                continue
            need = max(0.25 * x_h, 1.6 * letter_gap)
        elif a.isdigit() and b in ".," or a in ".," and b.isdigit():
            continue
        elif b in _NO_SPACE_BEFORE or a in _NO_SPACE_AFTER or a in _DASHES or b in _DASHES:
            continue
        g = gap_between(centre[q], centre[q + 1])
        if g is None or g[1] - g[0] < need:
            continue
        pos = int(round((g[0] + g[1]) / 2 / px))
        out.append(min(max(pos, ta1 + 1), tb0))
    return out


_LEX_MIN_LEN = 5
_LEX_MIN_RATIO = 0.05  # p(второго символа) / p(первого) в лучшем кадре буквы
_LEX_SHORT_LEN, _LEX_SHORT_RATIO = 7, 0.15  # короче 7 букв — одна замена и уверенней
_LEX_MAX_POS = 6


def _lexicon_fix(top2: tuple, known) -> str:
    """Незнакомое словарю русское слово → словарное, если для этого достаточно
    заменить 1–2 буквы на те, что модель в тех же кадрах считала вторыми по
    вероятности («момснта» → «момента», если «е» была второй для «с»).
    Не трогаются: знакомые слова, слова короче 5 букв, части слов у дефиса и
    переноса, слова со смешанным регистром (коды), латиница и цифры."""
    idx, p1, idx2, p2, chars = top2
    runs = []  # [символ, вторая буква, отношение вероятностей]
    t, n = 0, len(idx)
    while t < n:
        j = t
        while j + 1 < n and idx[j + 1] == idx[t]:
            j += 1
        if idx[t] != 0:
            best = t + int(np.argmax(p1[t : j + 1]))
            runs.append([chars[idx[t]], chars[idx2[best]] if idx2[best] else "", float(p2[best] / max(p1[best], 1e-6))])
        t = j + 1
    sym = [r[0] for r in runs]
    q = 0
    while q < len(runs):
        if sym[q] not in _RUS_LETTERS:
            q += 1
            continue
        e = q
        while e < len(runs) and sym[e] in _RUS_LETTERS:
            e += 1
        word = "".join(sym[q:e])
        hyphen = q > 0 and sym[q - 1] in _DASHES or e < len(sym) and sym[e] in _DASHES
        cased = word.islower() or word.isupper() or word[0].isupper() and word[1:].islower()
        short = e - q < _LEX_SHORT_LEN
        # короткое слово в конце строки может быть началом слова с переносом
        tail = short and all(not ch.isalnum() for ch in sym[e:])
        if e - q >= _LEX_MIN_LEN and not hyphen and not tail and cased and not known(word.lower()):
            min_ratio = _LEX_SHORT_RATIO if short else _LEX_MIN_RATIO
            cands = sorted(
                (p for p in range(q, e) if runs[p][1] in _RUS_LETTERS and runs[p][2] >= min_ratio),
                key=lambda p: -runs[p][2],
            )[:_LEX_MAX_POS]
            best_w, best_s = None, 0.0
            for k in range(1, 2 if short else 3):
                for combo in itertools.combinations(cands, k):
                    if k > 1 and q in combo:
                        continue
                    w = list(sym[q:e])
                    s = 1.0
                    for p in combo:
                        alt = runs[p][1]
                        w[p - q] = alt.upper() if sym[p].isupper() else alt.lower()
                        s *= runs[p][2]
                    cand = "".join(w)
                    if s > best_s and known(cand.lower()):
                        best_w, best_s = cand, s
                if best_w:
                    break
            if best_w:
                sym[q:e] = list(best_w)
        q = e
    return "".join(sym).strip()


_lexicon_cache: dict[str, object] = {}


def load_lexicon():
    """Функция «слово есть в словаре русского языка» (pymorphy3) или None, если
    pymorphy3 не установлен."""
    if "fn" not in _lexicon_cache:
        try:
            import pymorphy3

            morph = pymorphy3.MorphAnalyzer()
            _lexicon_cache["fn"] = functools.lru_cache(maxsize=200_000)(morph.word_is_known)
        except Exception as exc:  # noqa: BLE001
            log.warning("paddle: pymorphy3 not available, lexicon correction disabled (%s)", exc)
            _lexicon_cache["fn"] = None
    return _lexicon_cache["fn"]


def _insert_spaces(alt: tuple, pos: list[int], space: int) -> tuple:
    idx, prob, idx_r, prob_r, *rest = alt
    return (np.insert(idx, pos, space), np.insert(prob, pos, 1.0),
            np.insert(idx_r, pos, space), np.insert(prob_r, pos, 1.0), *rest)


def _split_points(img: np.ndarray, max_ratio: float) -> list[tuple[int, bool]]:
    """Где резать слишком длинную строку (чтобы paddlex её не сжимал): по самым
    широким промежуткам; (x, промежуток шириной с пробел)."""
    h, w = img.shape[:2]
    limit = int(max_ratio * h)
    if w <= limit:
        return []
    gaps, x_h = _blank_runs(img)
    cuts, start = [], 0
    while w - start > limit:
        lo, hi = start + limit // 2, start + limit
        cand = [g for g in gaps if lo <= (g[0] + g[1]) // 2 < hi]
        if cand:
            g0, g1 = max(cand, key=lambda g: g[1] - g[0])
            x, wide = (g0 + g1) // 2, g1 - g0 >= 0.45 * x_h
        else:
            ink = (_gray(img[:, lo:hi]) < 128).sum(axis=0)
            x, wide = lo + int(np.argmin(ink)), False
        cuts.append((x, wide))
        start = x
    return cuts


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _runs_on_cpu(device: Optional[str]) -> bool:
    if device:
        return device.lower().startswith("cpu")
    try:
        import paddle

        return not (paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
    except Exception:  # noqa: BLE001
        return True


DET_MAX_BANDS = 12


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc)
    return "ResourceExhausted" in msg or "out of memory" in msg.lower()


def _free_gpu_cache() -> None:
    try:
        import paddle

        paddle.device.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


class PaddleEngine:
    """Один экземпляр на документ (модели загружаются один раз на процесс)."""

    _models: dict[tuple, dict] = {}
    _init_lock = threading.Lock()
    _det_bands = 1  # >1 — видеопамяти не хватило на детекцию целой страницы

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._m: Optional[dict] = None
        self.version = ""

    # ------------------------------------------------------------ загрузка
    def ensure(self) -> None:
        if self._m is not None:
            return
        cfg = self.cfg
        key = (cfg.paddle_device, cfg.paddle_det_model, cfg.paddle_rec_model,
               cfg.paddle_rec_model_second, cfg.paddle_orientation_model, cfg.paddle_det_thresh,
               cfg.paddle_det_box_thresh, cfg.paddle_det_unclip_ratio, cfg.paddle_det_max_side)
        with self._init_lock:
            if key not in self._models:
                self._models[key] = self._load()
        self._m = self._models[key]
        self.version = self._m["version"]

    def _load(self) -> dict:
        cfg = self.cfg
        try:
            import paddleocr
            from paddleocr import DocImgOrientationClassification, TextDetection, TextRecognition
        except Exception as exc:  # noqa: BLE001
            raise PaddleNotAvailableError(
                "PaddleOCR не установлен: pip install paddlepaddle-gpu (или paddlepaddle) "
                f"и paddleocr (см. REQUIREMENTS.md). Ошибка импорта: {exc}"
            ) from exc
        common = {"device": cfg.paddle_device} if cfg.paddle_device else {}
        if _runs_on_cpu(cfg.paddle_device):
            # paddle 3.x с oneDNN падает на этих моделях (ConvertPirAttribute2RuntimeAttribute)
            common["enable_mkldnn"] = False
        try:
            det = TextDetection(
                model_name=cfg.paddle_det_model,
                limit_side_len=64,
                limit_type="min",
                thresh=cfg.paddle_det_thresh,
                box_thresh=cfg.paddle_det_box_thresh,
                unclip_ratio=cfg.paddle_det_unclip_ratio,
                **common,
            )
        except Exception as exc:  # noqa: BLE001
            raise PaddleNotAvailableError(f"Не загрузилась модель детекции {cfg.paddle_det_model}: {exc}") from exc
        try:
            rec = TextRecognition(model_name=cfg.paddle_rec_model, **common)
            rec2 = None
            if cfg.paddle_rec_model_second and cfg.paddle_rec_model_second != cfg.paddle_rec_model:
                rec2 = TextRecognition(model_name=cfg.paddle_rec_model_second, **common)
            ori = DocImgOrientationClassification(model_name=cfg.paddle_orientation_model, **common)
        except Exception as exc:  # noqa: BLE001
            raise PaddleNotAvailableError(f"Не загрузились модели PaddleOCR: {exc}") from exc
        decoders = [self._hook_decoder(r) for r in (rec, rec2)]
        return {"det": det, "rec": rec, "rec2": rec2, "ori": ori, "decoder": decoders[0],
                "decoder2": decoders[1], "version": getattr(paddleocr, "__version__", "")}

    @staticmethod
    def _hook_decoder(rec) -> Optional[_ScriptDecoder]:
        if rec is None:
            return None
        pp = rec.paddlex_predictor
        if hasattr(pp, "post_op") and hasattr(pp.post_op, "character"):
            dec = _ScriptDecoder(pp.post_op)
            pp.post_op = dec
            return dec
        log.warning("paddle: CTC decoder not found, script decoding disabled")
        return None

    # ------------------------------------------------------------ вызовы
    def detect(self, img: np.ndarray) -> list[DetBox]:
        """Строки текста: ось-параллельные рамки по многоугольникам детектора."""
        self.ensure()
        if img.shape[0] < 8 or img.shape[1] < 8:
            return []
        bgr = _to_bgr(img)
        boxes = self._detect(bgr)
        # на полном разрешении детектор изредка не находит на странице ничего;
        # тогда повторяем на уменьшенной копии и берём вариант, покрывший больше чернил
        dark = _gray(img) < 128
        if dark.sum() > 0.0005 * dark.size:
            cov = _coverage(boxes, dark)
            if cov < 0.6:
                alt = self._detect(bgr, limit_side_len=self.cfg.paddle_det_fallback_side, limit_type="max")
                if _coverage(alt, dark) > cov:
                    log.debug("paddle: detection fallback %.2f -> %.2f", cov, _coverage(alt, dark))
                    boxes = alt
        return boxes

    def _detect(self, bgr: np.ndarray, **kw) -> list[DetBox]:
        """Детекция; если видеопамяти не хватило на всю страницу (карта занята другими
        процессами) — по горизонтальным полосам. После первой нехватки полосы
        используются сразу: на этой карте больше памяти уже не станет."""
        bands = PaddleEngine._det_bands
        while True:
            try:
                if bands <= 1:
                    return self._detect_once(bgr, **kw)
                return self._detect_banded(bgr, bands, **kw)
            except (MemoryError, RuntimeError) as exc:
                if not _is_oom(exc) or bands >= DET_MAX_BANDS:
                    raise
                bands = max(3, bands * 2)
                _free_gpu_cache()
                if bands > PaddleEngine._det_bands:
                    log.warning("paddle: not enough GPU memory for text detection, using %d horizontal bands", bands)
                    PaddleEngine._det_bands = bands

    def _detect_banded(self, bgr: np.ndarray, bands: int, **kw) -> list[DetBox]:
        """Полосы с перекрытием; рамка берётся из той полосы, в «ядро» которой попал её
        центр. Перекрытие больше половины высоты любой строки, поэтому такая строка
        в своей полосе целиком."""
        h = bgr.shape[0]
        overlap = max(96, h // 20)
        edges = [round(h * i / bands) for i in range(bands + 1)]
        out: list[DetBox] = []
        for c0, c1 in zip(edges, edges[1:]):
            y0, y1 = max(0, c0 - overlap), min(h, c1 + overlap)
            for b in self._detect_once(bgr[y0:y1], **kw):
                b = DetBox(b.x0, b.y0 + y0, b.x1, b.y1 + y0, b.score)
                if c0 <= (b.y0 + b.y1) / 2 < c1:
                    out.append(b)
        return out

    def _detect_once(self, bgr: np.ndarray, **kw) -> list[DetBox]:
        with self._lock:
            res = self._m["det"].predict(bgr, max_side_limit=self.cfg.paddle_det_max_side, **kw)[0]
        out = []
        h, w = bgr.shape[:2]
        for poly, score in zip(res["dt_polys"], res["dt_scores"]):
            p = np.asarray(poly)
            x0, y0 = np.clip(p.min(axis=0), 0, [w, h])
            x1, y1 = np.clip(p.max(axis=0), 0, [w, h])
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                out.append(DetBox(int(x0), int(y0), int(x1), int(y1), float(score)))
        return out

    def _run_rec(self, model: str, crops: Sequence[np.ndarray], idx: list[int]) -> dict[int, RecResult]:
        # близкие по ширине строки в одном батче — меньше паддинга
        order = sorted(idx, key=lambda i: crops[i].shape[1] / crops[i].shape[0])
        imgs = [_to_bgr(crops[i]) for i in order]
        dec = self._m["decoder" if model == "rec" else "decoder2"]
        bs = self.cfg.paddle_rec_batch_size
        with self._lock:
            if dec is not None:
                dec.clear()
            res = self._m[model].predict(imgs, batch_size=bs)
            frames = list(dec.frames) if dec is not None else []
            extras = list(dec.extras) if dec is not None else []
        if len(extras) != len(res) or len(frames) != len(res):
            frames, extras = [], [None] * len(res)
        out = {}
        for k, (i, r, ex) in enumerate(zip(order, res, extras)):
            text = str(r["rec_text"]).strip()
            top = None
            if frames:
                idx = frames[k]
                p1, idx2, p2 = dec.top2[k]
                if self.cfg.paddle_space_fix:
                    batch = imgs[k - k % bs : k - k % bs + bs]
                    stride = max(max(320, _resized_w(im)) for im in batch) / len(idx)
                    pos = _space_frames(idx, imgs[k], stride, dec.chars, dec.space)
                    if pos:
                        idx = np.insert(idx, pos, dec.space)
                        p1, idx2, p2 = np.insert(p1, pos, 1.0), np.insert(idx2, pos, 0), np.insert(p2, pos, 0.0)
                        text = dec.text(idx)
                        if ex is not None:
                            ex = _insert_spaces(ex, pos, dec.space)
                top = (idx, p1, idx2, p2, dec.chars)
            rr = RecResult(text, float(r["rec_score"]), ex)
            rr.top2 = top
            out[i] = rr
        return out

    def recognize(self, crops: Sequence[np.ndarray]) -> list[RecResult]:
        """Распознать вырезки строк (оттенки серого или BGR) одним батчем.

        Строки длиннее paddle_rec_max_ratio высот читаются кусками (по промежуткам
        между словами), иначе paddlex сжал бы их по ширине. Строки, где первая
        модель поставила нерусские буквы, перечитываются второй
        (paddle_rec_model_second); выбор варианта — в RecResult.resolved.
        """
        self.ensure()
        if not crops:
            return []
        out = [RecResult("", 0.0) for _ in crops]
        pieces: list[np.ndarray] = []
        owner: list[tuple[int, str]] = []  # кусок → (строка, разделитель перед ним)
        for i, c in enumerate(crops):
            if c is None or c.shape[0] < 4 or c.shape[1] < 4:
                continue
            x0, sep = 0, ""
            for x, wide in _split_points(c, self.cfg.paddle_rec_max_ratio):
                pieces.append(c[:, x0:x])
                owner.append((i, sep))
                x0, sep = x, " " if wide else ""
            pieces.append(c[:, x0:])
            owner.append((i, sep))
        if not pieces:
            return out
        valid = list(range(len(pieces)))
        recs = self._run_rec("rec", pieces, valid)
        if self._m["rec2"] is not None:
            again = [k for k in valid if foreign_letters(recs[k].text)]
            if again:
                for k, r in self._run_rec("rec2", pieces, again).items():
                    recs[k].second = r
        lex = load_lexicon() if self.cfg.paddle_lexicon else None
        if lex is not None:
            for r in recs.values():
                r.lexicon = lex
                if r.second is not None:
                    r.second.lexicon = lex
        groups: dict[int, list[tuple[RecResult, str]]] = {}
        for k, (i, sep) in enumerate(owner):
            groups.setdefault(i, []).append((recs[k], sep))
        for i, parts in groups.items():
            out[i] = parts[0][0] if len(parts) == 1 else RecResult.joined(parts)
        return out

    def orientation(self, img: np.ndarray) -> Optional[tuple[int, float]]:
        """(градусов повернуть по часовой, уверенность) или None."""
        self.ensure()
        with self._lock:
            res = self._m["ori"].predict(_to_bgr(img))[0]
        try:
            ccw = int(res["label_names"][0])
            conf = float(np.asarray(res["scores"]).ravel()[0])
        except (KeyError, IndexError, ValueError):
            return None
        return (360 - ccw) % 360, conf


def is_russian_context(texts: Sequence[str]) -> bool:
    """Таблица/страница русская: кириллицы заметно больше, чем других букв.
    Латинские двойники кириллицы («FOCT» вместо «ГОСТ») не в счёт: это и есть
    ошибка, которую исправляют в русском контексте."""
    cyr = other = 0
    for t in texts:
        for ch in t:
            if ch in _RUS_LETTERS:
                cyr += 1
            elif ch.isalpha() and ch not in _TWINS:
                other += 1
    return cyr >= 20 and cyr >= 2 * other
