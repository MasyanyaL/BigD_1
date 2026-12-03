
Автоматически: `python -m src.scripts.run_scenarios --out docs/test_protocol_auto.md`
(для T-01..T-15 нужны ролики в configs/scenarios.yaml).

| ID | Условие | Ожидаемый результат | Фактический результат | PASS/FAIL |
|---|---|---|---|---|
| T-04 | Человек входит в ROI | person_in_restricted_zone >=1 | person_detected=1, person_in_restricted_zone=1, ppe_helmet_missing=1, ppe_vest_missing=1; person_detected: на 0.17 с видео, задержка 0.1 с | PASS |
| T-07 | Каска отсутствует | ppe_helmet_missing >=1 | person_detected=1, person_in_restricted_zone=7, ppe_helmet_missing=14, spill_detected=1; spill_detected: на 0.13 с видео, задержка 0.1 с; person_detected: на 0.13 с видео, задержка 0.1 с | PASS |
| T-10 | Дым на тестовом видео | smoke_detected >=1 | fire_detected=1, smoke_detected=1, spill_detected=1; fire_detected: на 0.13 с видео, задержка 0.1 с; smoke_detected: на 0.23 с видео, задержка 0.2 с; spill_detected: на 0.47 с видео, задержка 0.1 с | PASS |
| T-11 | Туман / Облака (negative) | smoke_detected 0 | person_detected=1, spill_detected=1; person_detected: на 0.6 с видео, задержка 0.1 с; spill_detected: на 0.77 с видео, задержка 0.1 с | PASS |
| T-12 | Огонь на тестовом видео | fire_detected >=1 | fire_detected=1, smoke_detected=1, spill_detected=1; fire_detected: на 0.13 с видео, задержка 0.1 с; smoke_detected: на 0.23 с видео, задержка 0.2 с; spill_detected: на 0.47 с видео, задержка 0.1 с | PASS |
| T-13 | Фары / вспышки (negative) | fire_detected 0 | person_detected=1, person_in_restricted_zone=3, ppe_helmet_missing=10, ppe_vest_missing=9, spill_detected=1; spill_detected: на 0.17 с видео, задержка 0.2 с; person_detected: на 0.17 с видео, задержка 0.2 с | PASS |
| T-14 | Имитация разлива | spill_detected >=1 | ppe_helmet_missing=2, ppe_vest_missing=1, smoke_detected=1, spill_detected=1; spill_detected: на 0.16 с видео, задержка 0.2 с; smoke_detected: на 0.28 с видео, задержка 0.3 с | PASS |
| T-15 | Вода / мокрая поверхность (negative) | spill_detected 0 | smoke_detected=1; smoke_detected: на 0.29 с видео, задержка 0.3 с | PASS |


Вручную — по столбцу «Как проверить».

| ID | Условие | Как проверить | Ожидаемый результат | Фактический результат | PASS/FAIL |
|---|---|---|---|---|---|
| T-01 | Человек присутствует | run_scenarios, ролик с людьми | person_detected >= 1 | <ЗАПОЛНИТЬ> | |
| T-02 | Автомобиль присутствует | ролик с машиной; ПОСЛЕ исправления allowed_classes | в демо рамка car/truck/bus; vehicle_in_restricted_zone при въезде в зону | <ЗАПОЛНИТЬ> | |
| T-03 | Человек вне ROI | ролик, где человек не заходит в зону | person_in_restricted_zone == 0 | <ЗАПОЛНИТЬ> | |
| T-04 | Человек входит в ROI | datav/skater.mp4 | person_in_restricted_zone >= 1 | person_in_restricted_zone=1 (run_scenarios) | PASS |
| T-05 | Человек выходит из ROI | демо, этап 2; смотреть журнал «track_id=N потерян, событие закрыто» | после выхода нового события зоны нет | <ЗАПОЛНИТЬ> | |
| T-06 | Каска присутствует | ролик, где у всех каски | ppe_helmet_missing == 0 | <ЗАПОЛНИТЬ> | |
| T-07 | Каска отсутствует | datav/завод2.mp4 | ppe_helmet_missing >= 1 после n из m | ppe_helmet_missing=14 | PASS |
| T-08 | Жилет присутствует | ролик, где у всех жилеты | ppe_vest_missing == 0 | <ЗАПОЛНИТЬ> | |
| T-09 | Жилет отсутствует | workers.mov | ppe_vest_missing >= 1 | ppe_vest_missing есть в events/ (track 1, 14, 28, 39) | PASS (оформить через run_scenarios) |
| T-10 | Дым на видео | datav/проба.mp4 | smoke_detected, задержка <= 5 с | smoke_detected=1, задержка 0.2 с | PASS |
| T-11 | Пар/туман/облака | datav/cloud.mov | smoke_detected == 0 | smoke_detected=0 | PASS (нужен ещё пар или пыль, кроме облаков) |
| T-12 | Огонь на видео | datav/проба.mp4 | fire_detected >= 1 | fire_detected=1, задержка 0.1 с | PASS |
| T-13 | Яркий свет/фары | datav/завод1.mp4 | fire_detected == 0 | fire_detected=0 | PASS (убедись, что в ролике реально фары/сварка; иначе возьми другой) |
| T-14 | Имитация разлива | datav/spill2.mp4 | spill_detected >= 1 | spill_detected=1 | PASS, но см. примечание 1 |
| T-15 | Вода/мокрая поверхность | datav/water3.mov | spill_detected == 0 | spill_detected=0; но smoke_detected=1 (ЛП дыма) | PASS по spill; дефект см. примечание 2 |
| T-16 | Потеря камеры | демо, клавиша X; logs/camera_errors.log | camera_stream_lost + запись в лог | в camera_errors.log: «Потеряно соединение с камерой cam_01», 2 прогона | PASS |
| T-17 | Восстановление камеры | то же, через 5 с | camera_stream_restored | «Соединение восстановлено, простой 6.0-6.1 с» | PASS |
| T-18 | GET /health | Swagger или Invoke-RestMethod | HTTP 200, status=ok | HTTP 200, status=ok | PASS |
| T-19 | API недоступен потребителю | остановить сервис, проверить events/, запустить снова, GET /events?status=new | события на диске, статус new | после остановки на диске 457 event.json; после перезапуска API их вернул | PASS |
| T-20 | Сохранение события | открыть папку события | event.json и snapshot.jpg существуют | оба файла есть (snapshot 276 КБ) | PASS |

## Примечания и найденные дефекты

1. **Разлив даёт события на всех видео.** Сработал на T-07, T-10,
   T-11, T-13 и T-14 (на workers.mov: confidence 0.44, рамка в правом верхнем углу, 7 % кадра), где разливов
   нет. Значит T-14 «PASS» сам по себе ничего не доказывает. Действия: открыть snapshot этих событий,
   поднять порог spill (проверить 0.5 и 0.6 через POST /config/thresholds), зафиксировать в журнале экспериментов. Это - известное ложное срабатывание.
2. **T-15:** на ролике с водой сработал smoke_detected (0.29 с) — ЛП дыма на воде/бликах.
3. **T-10 и T-12 используют один ролик** (проба.mp4, где одновременно огонь и дым): допустимо, но лучше
   отдельные ролики; тогда видно, что огонь не вызывает дым и наоборот.
4. **Задержки 0.1-0.3 с** означают, что огонь/дым были уже в первых кадрах ролика; задержку «от первого
   признака» корректно показывать на ролике, где дым появляется постепенно.
