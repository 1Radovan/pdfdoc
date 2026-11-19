# pdfdoc

Библиотека: PDF (текстовый слой или скан) → объект `Document` с блоками, таблицами и уверенностью.
Используется как импорт функций в своём коде.

## Подключение

```bash
sudo apt-get install -y tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng tesseract-ocr-osd
pip install -r requirements.txt
pip install -e /путь/к/pdfdoc        # чтобы `import pdfdoc` работал из любого проекта
```

Для движка PaddleOCR (необязательно, Tesseract тогда не нужен; проверено на Python 3.13,
CUDA 12.9, paddlepaddle-gpu 3.4.0, paddleocr 3.7.0):

```bash
pip install paddlepaddle-gpu==3.4.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/   # или paddlepaddle для CPU
pip install -e "/путь/к/pdfdoc[paddle]"   # paddleocr + pymorphy3 (словарная правка, необязательна)
```

Модели (~200 МБ) скачиваются при первом запуске в `~/.paddlex/official_models`.

## Что импортировать

Всё импортируется из пакета `pdfdoc` (`pdfdoc/__init__.py` реэкспортирует функции из файлов ниже):

| Файл | Что в нём | Зачем |
|---|---|---|
| `pdfdoc/pipeline.py` | `process_pdf`, `process_bytes`, `process_folder` | функции обработки, возвращают `doc` |
| `pdfdoc/config.py` | `PipelineConfig` | настройки (папка для JSON, DPI, язык OCR, …) |
| `pdfdoc/models.py` | `Document`, `Block`, `BlockType` | результат и работа с ним |
| `pdfdoc/errors.py` | `PdfDocError`, `PdfOpenError`, `OcrEngineNotAvailableError` (`TesseractNotAvailableError`, `PaddleNotAvailableError`, `VlmNotAvailableError`) | исключения |

```python
from pdfdoc import process_pdf, process_bytes, process_folder, PipelineConfig, Document, PdfDocError
```

## Обработка файла → `doc`

```python
from pdfdoc import process_pdf, PipelineConfig

doc = process_pdf("docs/file.pdf")                                   # JSON сохранится рядом с PDF
doc = process_pdf("docs/file.pdf", save=False)                       # без записи JSON
doc = process_pdf("docs/file.pdf", PipelineConfig(output_dir="out")) # JSON в папку out/
```

Повторный вызов на том же файле берёт готовый JSON (если совпадают хеш файла и версия пайплайна).
Пересчитать заново: `PipelineConfig(skip_existing=False)`.

## OCR сканов через PaddleOCR

Формат результата тот же, меняется только распознавание сканов (строки текста и ячейки таблиц).
Поиск таблиц, поворот, выравнивание и классификация блоков общие с Tesseract.

```python
cfg = PipelineConfig(ocr_engine="paddle")                       # GPU 0, если есть, иначе CPU
cfg = PipelineConfig(ocr_engine="paddle", paddle_device="gpu:1")
doc = process_pdf("docs/scan.pdf", cfg)
```

То же через окружение для `PipelineConfig.from_env()`: `PDFDOC_OCR_ENGINE=paddle`, `PDFDOC_PADDLE_DEVICE=gpu:1`.
Остальные параметры `paddle_*` (модели, пороги детекции, словарная правка) описаны в `pdfdoc/config.py`.

Если GPU занят другими процессами и памяти на детекцию целой страницы не хватает, страница
детектируется горизонтальными полосами с перекрытием (3 → 6 → 12, в лог пишется предупреждение);
после первой нехватки памяти полосы используются сразу. На CPU oneDNN отключён: с ним
paddlepaddle 3.4 падает на моделях PP-OCRv5.

## OCR сканов мультимодальной LLM

Сканы читает модель с поддержкой изображений через OpenAI-совместимый API (vLLM и т. п.).
Сетка таблиц, поворот на малый угол, абзацы и классификация — свои, модель получает вырезки
отдельных ячеек и абзацев (параллельно) и определяет поворот страницы на 90/180/270.
Уверенность — средняя вероятность токенов ответа (если сервер отдаёт `logprobs`).

```python
cfg = PipelineConfig(ocr_engine="vlm", vlm_base_url="http://host:port/v1")   # модель — первая на сервере
cfg = PipelineConfig(ocr_engine="vlm", vlm_base_url="http://host:port/v1",
                     vlm_model="имя-модели", vlm_api_key="...")
doc = process_pdf("docs/scan.pdf", cfg)
```

Окружение: `PDFDOC_OCR_ENGINE=vlm`, `PDFDOC_VLM_BASE_URL`, `PDFDOC_VLM_MODEL`, `PDFDOC_VLM_API_KEY`.
Нагрузка на сервер: `vlm_concurrency` (запросов одновременно на процесс, 16) и `vlm_max_rps`
(запросов в секунду, 0 — без ограничения); `process_folder` умножает нагрузку на число процессов.
Если сервер перестал отвечать (перезапуск), запросы ждут его до `vlm_server_wait_s` (600 с), затем
`VlmNotAvailableError`. Фрагменты, на которые модель так и не ответила, остаются пустыми, а в
`doc.warnings` пишется, сколько их. Прокси из окружения не используется (`vlm_use_env_proxy`).

## Работа с `doc`

```python
for t in doc.tables():                    # все таблицы (или doc.tables(page=1))
    print(t.page, t.table_cells)          # матрица ячеек: list[list[str]]
    print(t.table_md, t.html)             # то же в markdown / HTML с объединениями
    print(t.table_cell_confidence)        # уверенность по ячейкам (для сканов)

text = doc.full_text()                    # весь текст документа
blocks = doc.page_blocks(1)               # блоки страницы 1
heads = doc.blocks_of_type("header")      # блоки нужного типа
for b in doc.low_confidence(0.7):         # что стоит проверить вручную
    print(b.block_id, b.as_text())
print(doc.warnings)                       # предупреждения пайплайна
```

## Готовый результат без повторной обработки

```python
from pdfdoc import Document

doc = Document.load("docs/file.json")            # из файла
json_str = doc.to_json()                         # в строку (БД, API)
doc = Document.model_validate_json(json_str)     # из строки
```

## Из памяти (загрузка по HTTP и т. п.)

```python
from pdfdoc import process_bytes

doc = process_bytes(uploaded_bytes, "upload.pdf")   # JSON не сохраняется
```

## Папка целиком

`process_folder` запускает несколько процессов, поэтому нужен `if __name__ == "__main__":`.

```python
from pdfdoc import process_folder

if __name__ == "__main__":
    report = process_folder("/data/docs", workers=8)   # JSON рядом с каждым PDF
    print(report.processed, report.skipped, report.failed)
```

## Ошибки

```python
from pdfdoc import process_pdf, PdfOpenError, OcrEngineNotAvailableError

try:
    doc = process_pdf(path)
except PdfOpenError:                 # битый / зашифрованный / не PDF
    ...
except OcrEngineNotAvailableError:   # для скана нет Tesseract (или языка rus) / PaddleOCR / сервера модели
    ...
```
