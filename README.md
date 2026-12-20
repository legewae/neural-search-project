# Норма

Правовой справочник с нейронным поиском.

Опишите ситуацию своими словами или введите номер статьи — «Норма» найдёт
нужную норму, покажет санкцию и условия и даст ссылку на официальный текст.
Это справочник, а не юридическая консультация.

## Статус

Готово к сдаче: корпус (176 документов), поиск (BM25, нейронный, гибрид),
оценка качества, сайт, RAG (`/ask`, `/explain/{id}`), Docker.
Опциональный этап 6 (агент с уточняющими вопросами) не реализован.
Статус этапов — [docs/work-plan.md](docs/work-plan.md).

## RAG: объяснения простыми словами

- `/ask?q=…` — поиск находит топ-5 документов, LLM объясняет их простыми словами
  со ссылками `[n]` на источники — сноски кликабельны и ведут на статьи;
- `/explain/{id}` — объяснение конкретной статьи;
- ответ модели рендерится из Markdown: заголовки, списки, жирный, курсив, ссылки;
- при генерации показывается оверлей «Модель готовит ответ…», кнопки блокируются;
- повторные вопросы отдаются из кэша (1 час), лимит LLM — 8 запросов за 5 минут
  на IP с паузой 2 секунды, длина запроса — до 500 символов;
- без ключа API или при ошибке работает откат: ответ по полям статьи.

LLM: `routerai.ru`, OpenAI-совместимый API, модель `deepseek/deepseek-chat-v3.1`.
Ключ хранится в `.env` (в git не попадает). Подробно — [docs/rag.md](docs/rag.md).

## Как работает поиск

Подробно и простыми словами — [docs/how-search-works.md](docs/how-search-works.md).
Коротко: запрос расширяется юридическими терминами (словарь
`data/synonyms.yaml`, ~200 правил), превращается в вектор моделью `e5-large` с
обязательными префиксами `query:`/`passage:` и сравнивается с векторами
документов по косинусной близости. У каждой статьи есть алиасы — бытовые
фразы («стащил шоколадку»); для e5-large они индексируются отдельными
векторами, для BM25 дописываются в конец чанков. Параллельно работает BM25 по
словам; результаты объединяются алгоритмом RRF.

## Скриншоты

![Главная](docs/screenshots/home.png)

![Выдача по номеру статьи](docs/screenshots/search.png)

![Страница статьи](docs/screenshots/article.png)

![Ответ простыми словами](docs/screenshots/answer.png)

## Результаты

40 запросов (20 ситуаций, 10 терминов, 10 номеров статей):

| метод | recall@5 | MRR |
|---|---|---|
| neural (e5-large) | 0.925 | 0.881 |
| bm25 | 0.875 | 0.782 |
| **hybrid (RRF)** | **0.975** | **0.886** |

Почему выбрана e5-large, а не MiniLM или mpnet — [docs/model-comparison.md](docs/model-comparison.md).

## Стек

- Python 3.12
- `fastembed` + `intfloat/multilingual-e5-large` — эмбеддинги через ONNX, без torch
- numpy-индекс, свой BM25 со стеммингом, гибрид через RRF
- FastAPI + Jinja2 — сайт
- routerai.ru / DeepSeek — объяснения простыми словами
- Docker + compose — запуск одной командой

## Быстрый старт

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env            # вписать LLM_API_KEY
.venv\Scripts\python.exe scripts\build_index.py   # скачает модель ~2.2 ГБ
```

Поиск из консоли:

```powershell
.venv\Scripts\python.exe scripts\search.py "попал в дтп погиб человек"
.venv\Scripts\python.exe scripts\search.py "264 ч 3" --mode bm25
.venv\Scripts\python.exe scripts\search.py "кража" --code uk --article 158
```

Оценка:

```powershell
.venv\Scripts\python.exe scripts\evaluate.py
.venv\Scripts\python.exe scripts\test_regression.py
```

Веб-сайт:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8765
```

Открыть http://127.0.0.1:8765. Смоук-тест страниц:

```powershell
.venv\Scripts\python.exe scripts\smoke_web.py
```

## Запуск в Docker

```powershell
Copy-Item .env.example .env   # вписать LLM_API_KEY, если нужно объяснение
docker compose up --build
```

Первый запуск скачивает модель e5-large (~2.2 ГБ) и собирает индекс — это
занимает несколько минут. Модель и индекс лежат в томах `fastembed_cache` и
`artifacts`, поэтому перезапуск быстрый. Сайт: http://127.0.0.1:8765,
проверка: `/health`.

## Структура

```
data/articles/   статьи кодексов в YAML (151, у всех алиасы)
data/guides/     разборы ситуаций (15)
data/glossary/   термины (10)
data/synonyms.yaml  бытовые слова → юридические термины
data/eval/       датасет оценки, 40 запросов
data/raw/        скачанный HTML (в git не попадает)
docs/            домен, источники, план, как работает поиск, выбор моделей, RAG
scripts/         загрузчик, валидатор, алиасы, сборка индекса, поиск, оценка
src/             корпус, чанкинг, BM25, эмбеддинги, индекс, расширение, поиск, RAG
artifacts/       индекс и отчёт оценки (генерируется)
Dockerfile, docker-compose.yml  сборка и запуск в контейнере
```
