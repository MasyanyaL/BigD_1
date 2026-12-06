# Industrial Vision

Учебный модуль технического зрения для промышленного мобильного роботизированного комплекса:
получает видеопоток, находит людей, технику, СИЗ, дым, огонь и разливы, формирует события с
доказательством (snapshot + event.json), отдаёт их по REST API и измеряет собственную производительность.

## Что реализовано

| Функция | Реализация | event_type |
|---|---|---|
| Видеопоток, reconnect (F-01, F-12) | `src/capture` (файл, USB, RTSP по TCP, буфер 1 кадр) | `camera_stream_lost`, `camera_stream_restored` |
| Люди и транспорт + трекинг (F-02, F-03) | YOLO + ByteTrack: `src/inference`, `src/tracking` | `person_detected` |
| Контролируемые зоны ROI (F-04) | `src/zones`, `src/events/engine.py` | `person_in_restricted_zone`, `vehicle_in_restricted_zone` |
| СИЗ: каска, жилет (F-05) | person → crop → PPE-модель: `src/analytics/ppe.py`, `src/events/ppe_engine.py` | `ppe_helmet_missing`, `ppe_vest_missing` |
| Дым и огонь (F-06, F-07) | n из m, cooldown, цветовой фильтр огня: `src/events/detection_engine.py` | `smoke_detected`, `fire_detected` |
| Разлив (F-08, исследовательская часть) | модель `spill`, то же правило n из m | `spill_detected` |
| События и evidence (F-09) | `src/events/storage.py` | `events/ГГГГ/ММ/ДД/<uuid>/event.json + snapshot.jpg` |
| REST API (F-10) | `src/api`, `src/service.py` | см. раздел «API» |
| Журналы с ротацией (F-11) | `src/logging/setup.py` | `logs/application.log`, `ai_events.log`, `camera_errors.log`, `system_monitor.log` |
| Benchmark и мониторинг | `src/monitoring`, `src/scripts/benchmark*.py` | `docs/benchmark_*.md` |

Схема архитектуры: [docs/architecture.md](docs/architecture.md).

## Установка

Нужен Python 3.10+ (проверено на 3.12), Windows PowerShell.

```powershell
git clone https://github.com/MasyanyaL/BigD_1
cd <папка проекта>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Для GPU сначала установите PyTorch с CUDA по инструкции pytorch.org, затем `requirements.txt`.
Точные версии, на которых всё проверялось: `requirements-lock.txt`.

## Веса моделей, видео и датасеты

Веса, видео и датасеты в Git не хранятся (большой размер).

- Веса положите в `models/`; откуда взять каждый файл — в [models/README.md](models/README.md).
- Видео положите в `datav/` (имена — в `configs/scenarios.yaml` и `demo.sources` конфигурации).
- Датасеты (нужны только для `eval_thresholds`) положите в `datasets/ppe`, `datasets/firesmoke`, `datasets/spill`
  (структура `train/valid/test` с `images` и `labels`, источники — в docs/dataset_card.md).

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

## Конфигурация

Всё настраивается в `configs/configuration.yaml`, в коде параметров нет:

| Параметр | Что меняет |
|---|---|
| `models.person_confidence`, `models.vehicle_confidence` | пороги событий для людей и транспорта |
| `models.<модель>.confidence`, `device`, `half`, `imgsz` | порог детектора, устройство, FP16, размер входа |
| `fire_smoke.fire/smoke.confidence`, `confirmation_n/m`, `cooldown_sec`, `color_check` | правила дыма и огня |
| `spill.*` | правило разлива |
| `zones.restricted_01` | полигон зоны в долях кадра (0..1) |
| `ppe.*` | правила СИЗ (`min_person_height_px`, n из m, `analyze_every_n_frames`, классы) |
| `events.*` | общие n из m, cooldown, `track_ttl_sec` |
| `storage.*` | папка событий, срок хранения, минимум свободного места |
| `service.*` | зацикливание видео, период мониторинга, пороги температуры и диска |

Источник видео не хранится:

```powershell
$env:CAMERA_SOURCE = "datav/workers.mov"                              # видеофайл
$env:CAMERA_SOURCE = "0"                                               # USB-камера
$env:CAMERA_SOURCE = "rtsp://user:password@192.168.1.10/stream"       # IP-камера
```

## Запуск

GATE 1: видеопоток, FPS, потеря и восстановление (клавиша X — имитация обрыва, Q — выход):

```powershell
python -m src.capture.video_demo --source datav/workers.mov
```

Демонстрация с окном (клавиши: 1 models, 2 tracking, 3 ppe, 4 fire, 5 весь конвейер, X обрыв камеры,
SPACE пауза, R сначала, H панель, S скриншот, Q выход):

```powershell
python -m src.scripts --stage pipeline --source datav/workers.mov
```

Сервис с REST API (модели грузятся при старте, дождитесь `Application startup complete`):

```powershell
$env:CAMERA_SOURCE = "datav/workers.mov"
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Swagger: http://127.0.0.1:8000/docs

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

Формат события (`coordinates`: пиксели и нормированные значения):

```json
{
  "event_id": "9b124c8e-...",
  "event_type": "person_in_restricted_zone",
  "timestamp": "2026-12-05T10:30:15+00:00",
  "camera_id": "cam_01",
  "confidence": 0.91,
  "track_id": 15,
  "coordinates": {"x": 420.0, "y": 780, "x_norm": 0.42, "y_norm": 0.78, "frame_size": [1000, 1000], "bbox": [380, 400, 460, 780], "polygon": [[...]]},
  "zone_id": "restricted_01",
  "snapshot": "2026/12/05/9b124c8e-.../snapshot.jpg",
  "status": "new"
}
```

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


```powershell
$env:PYTHONUTF8 = "1"
# 1. Сценарии T-01..T-20 -> протокол испытаний
python -m src.scripts.run_scenarios --out docs/test_protocol_auto.md
# 2. API и хранилище (сервис запущен в другом окне)
python -m src.scripts.api_check --base http://127.0.0.1:8000 --events-root events --out docs/api_check.md
# 3. Подбор порога на целевых и негативных роликах
python -m src.scripts.sweep --rule spill --values 0.5 0.6 0.7 0.8 --videos datav/spill2.mp4 datav/workers.mov datav/water3.mov --max-frames 400 --out docs/sweep_spill.md
# 4. Метрики моделей: Precision/Recall/F1 по порогам + mAP
python -m src.scripts.eval_thresholds --model models/last_last_ppe_yolo8.pt --data configs/dataset1.yaml --split test
python -m src.scripts.eval_thresholds --model models/best0611firedoobuch.pt --data configs/dataset2.yaml --split test
python -m src.scripts.eval_thresholds --model models/bestspill2.pt --data configs/dataset3.yaml --split test
# 5. Производительность
python -m src.scripts.benchmark --source datav/workers.mov --frames 300 --warmup 20 --title "ПК, .pt" --out docs/benchmark_pc_pt.md
python -m src.scripts.export_onnx --model models/yolov8n.pt
python -m src.scripts.benchmark_models --source datav/workers.mov --models models/yolov8n.pt models/yolov8n.onnx --out docs/benchmark_models.md
# 6. Юнит- и интеграционные тесты
python -m pytest -q
```

Ожидаемый результат: все сценарии PASS (или SKIP при отсутствии ролика), в `events/` появляются папки событий,
в `logs/` четыре файла, `docs/api_check.md` без FAIL.

## Ролики, которые использовались для сценариев

| Файл в `datav/` | Что должно быть в ролике | Сценарии |
|---|---|---|
| `workers.mov` | рабочие, у части нет жилета/каски | T-01, T-09, T-16, T-17 |
| `skater.mp4` | один человек пересекает кадр, заходит в зону и выходит | T-03, T-04, T-05 |
| `cars.mp4` | автомобиль въезжает в зону (нижняя середина рамки попадает в полигон) | T-02 |
| `ppe_ok.mp4` | все люди в каске и жилете, крупно (выше `min_person_height_px`) | T-06, T-08 |
| `завод2.mp4` | люди без каски | T-07 |
| `smoke_only.mp4` | дым без огня, желательно постепенно нарастающий | T-10 |
| `fire_only.mp4` | огонь без дыма | T-12 |
| `cloud.mov`, `steam.mp4` | облака; пар/туман/пыль | T-11, T-11b |
| `headlights.mp4`, `завод1.mp4` | фары, сварка, яркие лампы | T-13, T-13b |
| `spill2.mp4` | безопасная имитация разлива | T-14 |
| `water3.mov` | вода, мокрый бетон, отражения | T-15 |

## Структура

```
configs/    configuration.yaml, bytetrack.yaml, dataset*.yaml, scenarios.yaml
docs/       architecture, model_card, dataset_card, experiments_journal, test_protocol, benchmark_*, metrics
models/     веса (не в Git) + README с инструкцией
src/        capture, inference, tracking, zones, analytics, events, pipeline, monitoring, logging, api, scripts
tests/      unit и integration тесты
```

## Ограничения

Учебный прототип. Метрики относятся к собственному тестовому набору (см. Dataset Card и Model Card)
и не гарантируют промышленной безопасности. Известные ложные срабатывания и условия, в которых
система ненадёжна, описаны в docs/model_card.md. FPS на CPU ниже целевых 10 FPS; целевое значение достигается
на GPU/Edge-устройстве с оптимизированной моделью (результаты и условия — в docs/benchmark_*.md).
API без аутентификации и слушает только localhost. Температура на Windows недоступна (датчики не отдаются psutil).
