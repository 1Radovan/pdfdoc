"""Исключения пакета."""


class PdfDocError(Exception):
    """Базовое исключение pdfdoc."""


class PdfOpenError(PdfDocError):
    """PDF не открывается: повреждён, зашифрован или это не PDF."""


class OcrEngineNotAvailableError(PdfDocError):
    """Нужен OCR, но выбранный движок (Tesseract, PaddleOCR, сервер VLM) недоступен.

    Не перехватывается внутри пайплайна: без OCR результат по сканам был бы
    пустым, а причина — скрытой.
    """


class TesseractNotAvailableError(OcrEngineNotAvailableError):
    """Tesseract или его языковые данные не установлены."""


class PaddleNotAvailableError(OcrEngineNotAvailableError):
    """PaddlePaddle / PaddleOCR не установлены или модели не загрузились."""


class VlmNotAvailableError(OcrEngineNotAvailableError):
    """Сервер мультимодальной модели не задан, недоступен или не обслуживает нужную модель."""
