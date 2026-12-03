# Архитектура

Схема соответствует фактическому коду 

```mermaid
flowchart TD
    CAM["Камера / видеофайл"] --> SUP["CameraSupervisor: статус, reconnect, события lost/restored"]
    SUP --> PRE["Preprocessing: resize до max_width"]
    PRE --> GEN["general YOLO + ByteTrack: person, транспорт"]
    PRE --> FS["fire_smoke YOLO"]
    PRE --> SP["spill YOLO"]
    GEN --> ZONE["EventEngine: ROI, Track ID, n из m, cooldown"]
    GEN --> PPE["PPE: crop человека, PPE YOLO, PPEEventEngine"]
    GEN --> DE["DetectionEventEngine: person_detected, fire, smoke, spill"]
    FS --> DE
    SP --> DE
    ZONE --> ST[("EventStorage: event.json, snapshot.jpg, jsonl")]
    PPE --> ST
    DE --> ST
    SUP --> ST
    ST --> API["FastAPI: health, status, events, config"]
    PIPE["VisionPipeline: время стадий"] --> STATE["RuntimeState"]
    SYS["SystemMonitor: CPU, RAM, диск, температура, GPU"] --> STATE
    STATE --> API
    LOG["Журналы с ротацией: application, ai_events, camera_errors, system_monitor"]
```

## Ответственность модулей

| Модуль | Ответственность | Не делает |
|---|---|---|
| `capture/video_capture.py` | открыть источник, отдать кадр, EOF файла | не знает про нейросети |
| `capture/camera_monitor.py` | статус камеры, пауза между попытками, события lost/restored | не решает, что считать событием кадра |
| `inference/detector.py` | запустить модель, вернуть единый `Detection` (класс, confidence, bbox) | не формирует события |
| `tracking/` | присвоить Track ID, привести к нейтральному формату | не знает про зоны |
| `zones/geometry.py` | точка в полигоне, нормированные координаты в пиксели | — |
| `events/engine.py` | зона + трек + n из m + cooldown → `person/vehicle_in_restricted_zone` | не запускает модели |
| `events/ppe_engine.py` | СИЗ по crop человека → события нарушений | — |
| `events/detection_engine.py` | класс + порог + n из m + cooldown → дым, огонь, разлив, person_detected | не знает про YOLO |
| `events/storage.py` | event.json, snapshot, jsonl, retention, чтение для API | не зависит от API |
| `pipeline/pipeline.py` | один кадр через все модели и движки, время стадий | — |
| `monitoring/` | состояние, перцентили latency, ресурсы системы | — |
| `api/`, `service.py` | REST поверх хранилища и состояния; поток обработки | API не обрабатывает кадры |
| `logging/setup.py` | 4 журнала с ротацией по имени логгера | — |

Ключевые решения: детекция отделена от событий (событие зависит от условия, а не от одного кадра);
все пороги в YAML; события пишутся на диск независимо от API (не теряются при недоступном
потребителе, статус `new` → `delivered`); ошибка одной модели не останавливает остальные.
