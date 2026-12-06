# Веса моделей

Веса в Git не хранятся (большой размер, см. .gitignore). Скачайте файлы и положите в эту папку.

| Файл | Назначение | Классы | Откуда                                                                                                         |
|---|---|---|----------------------------------------------------------------------------------------------------------------|
| `yolov8n.pt` | общая модель: люди и транспорт | COCO (используются person, car, truck, bus, motorcycle, bicycle) | Ultralytics, скачивается автоматически при первом запуске или с https://github.com/ultralytics/assets/releases |
| `last_last_ppe_yolo8.pt` | СИЗ (каска, жилет) | helmet, no-helmet, no-vest, vest | <ссылка>                                                                                                       |
| `best0611firedoobuch.pt` | огонь и дым | fire, smoke | <ссылка>                                                                                              |
| `bestspill2.pt` | разлив (исследовательская) | oil | <ссылка>                                                                                              |

Проверка списка классов любой модели:

```powershell
python -c "from ultralytics import YOLO; print(YOLO('models/last_last_ppe_yolo8.pt').names)"
```

Обучение и метрики: docs/model_card.md, docs/experiments_journal.md. 
Датасеты: docs/dataset_card.md.