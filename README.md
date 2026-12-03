# Industrial Vision

Учебный модуль технического зрения для промышленного мобильного роботизированного комплекса:
получает видеопоток, находит людей, технику, СИЗ, дым, огонь и разливы, формирует события с
доказательством (snapshot + event.json), отдаёт их по REST API и измеряет собственную производительность.

## Что реализовано

| Функция | Реализация | event_type |
|---|---|---|
| Видеопоток, reconnect | `src/capture` (файл, USB, RTSP) | `camera_stream_lost`, `camera_stream_restored` |
| Люди и транспорт + трекинг | YOLO + ByteTrack, `src/inference`, `src/tracking` | `person_detected` |
| Контролируемые зоны ROI | `src/zones`, `src/events/engine.py` | `person_in_restricted_zone`, `vehicle_in_restricted_zone` |
| СИЗ (каска, жилет) | person → crop → PPE-модель, `src/events/ppe_engine.py` | `ppe_helmet_missing`, `ppe_vest_missing` |
| Дым и огонь | `src/events/detection_engine.py` (n из m, cooldown, фильтры) | `smoke_detected`, `fire_detected` |
| Разлив (исследовательская часть) | модель `spill`, то же правило | `spill_detected` |
| Хранилище событий | `src/events/storage.py` | `events/ГГГГ/ММ/ДД/<uuid>/event.json + snapshot.jpg` |
| REST API | `src/api`, `src/service.py` | см. раздел «API» |
| Журналы с ротацией | `src/logging/setup.py` | `logs/*.log` |
| Benchmark и мониторинг | `src/monitoring`, `src/scripts/benchmark*.py` | `docs/benchmark_*.md` |

Схема архитектуры: [docs/architecture.md](docs/architecture.md).

## Установка

Нужен Python 3.10+ (проверено на 3.12), Windows PowerShell.

```powershell
git clone <ЗАПОЛНИТЬ: ссылка на репозиторий>
cd <папка проекта>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Для GPU сначала установите PyTorch с CUDA по инструкции pytorch.org, затем requirements.txt.
Точные версии, на которых всё проверялось: `requirements-lock.txt`.

## Веса моделей и видео

Веса и видео в Git не хранятся (большой размер). Положите их в `models/` и `datav/`.
Откуда взять каждый файл — в [models/README.md](models/README.md).

## Конфигурация

Всё настраивается в `configs/configuration.yaml`, в коде параметров нет:

| Параметр | Что меняет |
|---|---|
| `models.person_confidence`, `models.*.confidence` | пороги детекции |
| `fire_smoke.fire/smoke.confidence`, `confirmation_n/m`, `cooldown_sec` | правила дыма и огня |
| `spill.*` | правило разлива |
| `zones.restricted_01` | полигон зоны в долях кадра (0..1) |
| `ppe.*` | правила СИЗ (min_person_height_px, n из m, analyze_every_n_frames) |
| `events.*` | общие n из m, cooldown, track_ttl |

Источник видео не хранится в файле (чтобы не светить пароль камеры):

```powershell
$env:CAMERA_SOURCE = "datav/workers.mov"                              # видеофайл
$env:CAMERA_SOURCE = "0"                                               # USB-камера
$env:CAMERA_SOURCE = "rtsp://user:password@192.168.1.10/stream"       # IP-камера
```

## Запуск

Демонстрация с окном (клавиши: 1 models, 2 tracking, 3 ppe, 4 fire, 5 весь конвейер, X имитация
обрыва камеры, SPACE пауза, R сначала, H панель, S скриншот, Q выход):

```powershell
python -m src.scripts --stage pipeline --source datav/workers.mov
```

Сервис с REST API:

```powershell
$env:CAMERA_SOURCE = "datav/workers.mov"
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

После строки `Application startup complete` откройте http://127.0.0.1:8000/docs (Swagger).

## API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | жив ли API |
| GET | `/status` | камера, FPS, модели, latency, число событий |
| GET | `/cameras` | камеры (пароли скрыты) |
| GET | `/metrics` | latency по стадиям, CPU/RAM/диск/температура/GPU |
| GET | `/events` | список; фильтры `limit`, `event_type`, `status`, `since` |
| GET | `/events/{id}` | событие или 404 |
| GET | `/events/{id}/snapshot` | снимок-доказательство |
| POST | `/events/{id}/ack` | потребитель подтвердил получение: `new` → `delivered` |
| GET/POST | `/config/thresholds` | пороги confidence «на лету» |
| GET/POST | `/config/zones` | полигоны зон «на лету» |

## Проверка

```powershell
python -m pytest -q                                        # unit + integration тесты
python -m src.scripts.run_scenarios --out docs/test_protocol_auto.md   # сценарии T-xx на видео
python -m src.scripts.benchmark --source datav/workers.mov --frames 300 --warmup 20 --out docs/benchmark_pc_pt.md
python -m src.scripts.export_onnx --model models/yolov8n.pt
python -m src.scripts.benchmark_models --source datav/workers.mov --models models/yolov8n.pt models/yolov8n.onnx --out docs/benchmark_models.md
python -m src.scripts.eval_thresholds --model models/<fire_smoke>.pt --data configs/dataset2.yaml --split test
```

Ожидаемый результат: тесты зелёные; в `events/` появляются папки событий; в `logs/` четыре файла
(`application.log`, `ai_events.log`, `camera_errors.log`, `system_monitor.log`).

## Структура

```
configs/    configuration.yaml, bytetrack.yaml, dataset*.yaml, scenarios.yaml
docs/       architecture, model_card, dataset_card, experiments_journal, test_protocol, benchmark_*
models/     веса (не в Git) + README с инструкцией
src/        capture, inference, tracking, zones, analytics, events, pipeline, monitoring, logging, api, scripts
tests/      unit и integration тесты
```

## Ограничения

Учебный прототип. Метрики относятся к собственному тестовому набору (см. Dataset Card и Model Card)
и не гарантируют промышленной безопасности. Известные ложные срабатывания и условия, в которых
система ненадёжна, описаны в docs/model_card.md. API без аутентификации и слушает только localhost.
