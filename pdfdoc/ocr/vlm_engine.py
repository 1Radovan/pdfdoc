"""Распознавание вырезок скана мультимодальной LLM (ocr_engine="vlm").

Модель вызывается через OpenAI-совместимый API (vLLM, SGLang, …):
``POST {base_url}/chat/completions`` с изображением в data-URL. Каждая вырезка —
ячейка таблицы или абзац — отдельный запрос; запросы страницы идут параллельно.
Уверенность — средняя вероятность токенов ответа (если сервер отдаёт logprobs).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from pdfdoc.config import PipelineConfig
from pdfdoc.errors import VlmNotAvailableError
from pdfdoc.ocr.image import rotate90_image

log = logging.getLogger("pdfdoc")

SYSTEM_PROMPT = (
    "Ты — система оптического распознавания текста (OCR) для русских деловых документов. "
    "Отвечай только распознанным текстом, без пояснений, комментариев и разметки."
)
CELL_PROMPT = (
    "На изображении — содержимое одной ячейки таблицы со скана. Перепиши весь текст "
    "дословно, символ в символ: сохрани регистр, пунктуацию, пробелы внутри чисел и "
    "разбиение на строки. Ничего не исправляй, не переводи, не дополняй. "
    "Если текста нет, ответь: ПУСТО"
)
TEXT_PROMPT = (
    "На изображении — фрагмент скана документа. Перепиши весь текст дословно, символ в "
    "символ, строка за строкой, как на изображении: сохрани регистр, пунктуацию и "
    "пробелы внутри чисел. Ничего не исправляй, не переводи, не дополняй. "
    "Если текста нет, ответь: ПУСТО"
)
ORIENTATION_PROMPT = (
    "Посмотри на страницу документа. Текст на ней может быть повёрнут. На сколько градусов "
    "по часовой стрелке нужно повернуть изображение, чтобы текст читался нормально "
    "(строки горизонтально, сверху вниз)? Ответь одним числом: 0, 90, 180 или 270."
)

_EMPTY_RE = re.compile(r"^[\s\W_]*пусто[\s\W_]*$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[\w-]*\n?|\n?```$")
_ORIENT_RE = re.compile(r"\b(0|90|180|270)\b")
ORIENT_SIDE = 1280  # px длинной стороны страницы для вопроса о повороте
MAX_IMAGE_BYTES = 600_000  # больше — JPEG/уменьшение, чтобы base64 уложился в лимит прокси (~1 МБ)


@dataclass
class VlmResult:
    text: str
    confidence: Optional[float]
    truncated: bool = False
    failed: bool = False


def _clean_answer(text: Optional[str]) -> str:
    t = (text or "").strip()
    t = _FENCE_RE.sub("", t).strip()
    if _EMPTY_RE.match(t):
        return ""
    return t


def _confidence(choice: dict) -> Optional[float]:
    """Средняя вероятность токенов ответа; None — сервер не отдал logprobs."""
    lp = (choice.get("logprobs") or {}).get("content") or []
    probs = [math.exp(t["logprob"]) for t in lp if t.get("token", "").strip() and t.get("logprob") is not None]
    if not probs:
        return None
    return sum(probs) / len(probs)


def _png_data_url(img: np.ndarray) -> str:
    h, w = img.shape[:2]
    if h < 32 or w < 32:  # слишком мелкие картинки модели не принимают или читают плохо
        img = cv2.copyMakeBorder(img, max(0, (32 - h + 1) // 2), max(0, (32 - h + 1) // 2),
                                 max(0, (32 - w + 1) // 2), max(0, (32 - w + 1) // 2),
                                 cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("cannot encode image")
    if len(png) <= MAX_IMAGE_BYTES:
        return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")
    # прокси перед моделью ограничивает размер запроса (nginx client_max_body_size):
    # крупные вырезки сканов отправляются в JPEG, при необходимости уменьшенными
    scale = 1.0
    while True:
        im = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("cannot encode image")
        if len(jpg) <= MAX_IMAGE_BYTES or scale < 0.3:
            return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii")
        scale *= 0.75


def max_tokens_for(img: np.ndarray, dpi: int, cap: int) -> int:
    """Потолок длины ответа по размеру вырезки: с запасом на мелкий шрифт, но так,
    чтобы зациклившаяся модель не писала тысячи токенов в маленькую ячейку."""
    h, w = img.shape[:2]
    lines = max(1.0, h / (0.08 * dpi))
    chars = max(1.0, w / (0.03 * dpi)) * lines
    return int(min(cap, 48 + chars))


# предохранитель: после серии отказов подряд сервер считается недоступным, запросы не отправляются
_BREAKER_STREAK = 6
_BREAKER_PAUSE = 30.0
_breaker = {"streak": 0, "open_until": 0.0}
_breaker_lock = threading.Lock()


def _breaker_open() -> bool:
    return time.time() < _breaker["open_until"]


def _breaker_record(ok: bool) -> None:
    with _breaker_lock:
        if ok:
            _breaker["streak"] = 0
            return
        _breaker["streak"] += 1
        if _breaker["streak"] >= _BREAKER_STREAK:
            if not _breaker_open():
                log.warning("vlm: %d failed requests in a row, pausing requests for %.0f s",
                            _breaker["streak"], _BREAKER_PAUSE)
            _breaker["open_until"] = time.time() + _BREAKER_PAUSE


class VlmEngine:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.base_url = (cfg.vlm_base_url or "").rstrip("/")
        if self.base_url and not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model: Optional[str] = cfg.vlm_model
        # trust_env=False: прокси из окружения не должен перехватывать запросы во внутреннюю сеть
        handlers = [] if cfg.vlm_use_env_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)
        self._pool: Optional[ThreadPoolExecutor] = None
        self._lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._next_slot = 0.0
        self._down_lock = threading.Lock()
        self._down_since: Optional[float] = None
        self._logprobs = True
        self._ready = False

    # ------------------------------------------------------------ HTTP

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.cfg.vlm_api_key:
            h["Authorization"] = f"Bearer {self.cfg.vlm_api_key}"
        return h

    def _request(self, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, headers=self._headers())
        with self._opener.open(req, timeout=timeout or self.cfg.vlm_timeout_s) as r:
            return json.load(r)

    def ensure(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            if not self.base_url:
                raise VlmNotAvailableError(
                    "ocr_engine='vlm' needs vlm_base_url (or PDFDOC_VLM_BASE_URL), "
                    "e.g. http://host:8000/v1"
                )
            try:
                models = [m["id"] for m in self._request("/models", timeout=30).get("data", [])]
            except urllib.error.HTTPError as e:
                hint = " (check vlm_api_key)" if e.code in (401, 403) else ""
                raise VlmNotAvailableError(f"VLM server {self.base_url}: HTTP {e.code}{hint}") from e
            except (urllib.error.URLError, OSError, ValueError) as e:
                raise VlmNotAvailableError(f"VLM server {self.base_url} is not reachable: {e}") from e
            if not models:
                raise VlmNotAvailableError(f"VLM server {self.base_url} serves no models")
            if self.model is None:
                self.model = models[0]
            elif self.model not in models:
                raise VlmNotAvailableError(
                    f"model {self.model!r} is not served by {self.base_url}; available: {', '.join(models)}"
                )
            self._pool = ThreadPoolExecutor(max_workers=self.cfg.vlm_concurrency, thread_name_prefix="pdfdoc-vlm")
            self._ready = True

    def _chat(self, img: np.ndarray, prompt: str, max_tokens: int) -> VlmResult:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": _png_data_url(img)}},
                    {"type": "text", "text": prompt},
                ]},
            ],
            "chat_template_kwargs": {"enable_thinking": self.cfg.vlm_enable_thinking},
        }
        if self._logprobs:
            body["logprobs"] = True
        last: Optional[Exception] = None
        attempt = 0
        while attempt <= self.cfg.vlm_retries:
            if _breaker_open():
                return VlmResult("", None, failed=True)
            self._throttle()
            try:
                resp = self._request("/chat/completions", body)
                choice = resp["choices"][0]
                text = _clean_answer(choice.get("message", {}).get("content"))
                _breaker_record(True)
                return VlmResult(text, _confidence(choice), truncated=choice.get("finish_reason") == "length")
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode("utf-8", "replace")
                if e.code == 400 and "logprobs" in body and "logprob" in detail.lower():
                    self._logprobs = False
                    body.pop("logprobs")
                    continue
                if e.code < 500 and e.code != 429:
                    raise VlmNotAvailableError(f"VLM request rejected: HTTP {e.code}: {detail}") from e
                last = e
            except (urllib.error.URLError, ConnectionError) as e:
                # сервер не принимает соединения (перезапуск): ждём его, а не тратим повторы
                last = e
                if self._wait_for_server(e):
                    continue
            except (OSError, ValueError, KeyError) as e:  # таймаут ответа, обрыв, битый JSON
                last = e
            attempt += 1
            time.sleep(min(10.0, 1.5 ** attempt))
        log.warning("vlm: request failed after %d attempts: %s", self.cfg.vlm_retries + 1, last)
        _breaker_record(False)
        return VlmResult("", None, failed=True)

    def _throttle(self) -> None:
        """Не чаще vlm_max_rps запросов в секунду на процесс (0 — без ограничения)."""
        if not self.cfg.vlm_max_rps:
            return
        step = 1.0 / self.cfg.vlm_max_rps
        with self._rate_lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + step
        if start > now:
            time.sleep(start - now)

    def _wait_for_server(self, err: Exception) -> bool:
        """Один поток опрашивает /models, остальные ждут его. Сервер не вернулся за
        vlm_server_wait_s — VlmNotAvailableError: результат без распознанного текста
        хуже явной ошибки. False — сервер на /models отвечает: ошибка не из-за
        перезапуска, запрос повторяется как обычный."""
        with self._down_lock:
            if self._down_since is None:
                try:
                    self._request("/models", timeout=10)
                    return False
                except (urllib.error.URLError, ConnectionError, OSError):
                    pass
                self._down_since = time.monotonic()
                log.warning("vlm: server %s is not accepting connections (%s), waiting up to %.0f s",
                            self.base_url, err, self.cfg.vlm_server_wait_s)
            while True:
                waited = time.monotonic() - self._down_since
                if waited > self.cfg.vlm_server_wait_s:
                    raise VlmNotAvailableError(
                        f"VLM server {self.base_url} has not come back for {waited:.0f} s: {err}"
                    ) from err
                try:
                    self._request("/models", timeout=10)
                    log.warning("vlm: server %s is back after %.0f s", self.base_url, waited)
                    self._down_since = None
                    return True
                except (urllib.error.URLError, ConnectionError, OSError):
                    time.sleep(5.0)

    # ------------------------------------------------------------ API движка

    def read(self, items: Sequence[tuple[np.ndarray, str]]) -> list[VlmResult]:
        """Распознать вырезки параллельно. items — (изображение, 'cell' | 'text')."""
        self.ensure()
        if not items:
            return []
        dpi = self.cfg.dpi
        cap = self.cfg.vlm_max_tokens

        def run(item: tuple[np.ndarray, str]) -> VlmResult:
            img, kind = item
            prompt = CELL_PROMPT if kind == "cell" else TEXT_PROMPT
            return self._chat(img, prompt, max_tokens_for(img, dpi, cap))

        assert self._pool is not None
        return list(self._pool.map(run, items))

    def _ask_rotation(self, img: np.ndarray) -> Optional[int]:
        r = self._chat(img, ORIENTATION_PROMPT, 8)
        m = _ORIENT_RE.search(r.text)
        return int(m.group(1)) if m else None

    def orientation(self, img: np.ndarray) -> Optional[int]:
        """Поворот по часовой (0/90/180/270), который выпрямит страницу; None — не ясно.

        Модели уверенно отличают прямой текст от перевёрнутого, но путают
        направление поворота на бок. Поэтому «на боку» перепроверяется: изображение
        поворачивается на 90°, и модель отвечает, прямо оно теперь или вверх ногами.
        """
        self.ensure()
        h, w = img.shape[:2]
        k = ORIENT_SIDE / max(h, w)
        small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        first = self._ask_rotation(small)
        if first in (0, 180) or first is None:
            return first
        second = self._ask_rotation(rotate90_image(small, 90))
        if second == 0:
            return 90
        if second == 180:
            return 270
        return None
