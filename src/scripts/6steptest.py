"""Этап: ppe. Тонкая обёртка над единым демо (src/demo)."""
import sys

from src.scripts.app import main

if __name__ == "__main__":
    main(["--stage", "ppe", *sys.argv[1:]])



# from __future__ import annotations
#
# import argparse
# import logging
# import time
#
# import cv2
# import yaml
#
# from src.capture.video_capture import VideoSource
# from src.monitoring.fps import FPSMeter
#
# from src.inference.detector import Detector
# from src.inference.vizualization import draw_detections
#
# from src.analytics.ppe import PPEAnalyzer
# from src.events.ppe_engine import PPEEventEngine
#
#
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s %(levelname)s %(message)s",
# )
#
# logger = logging.getLogger(__name__)
#
#
# def load_config(path: str = "configs/configuration.yaml") -> dict:
#     with open(path, "r", encoding="utf-8") as file:
#         return yaml.safe_load(file)
#
#
# def main() -> None:
#     parser = argparse.ArgumentParser(
#         description="Industrial Vision - Stage 6 PPE Control"
#     )
#
#     parser.add_argument(
#         "--source",
#         required=True,
#         help="Путь к видеофайлу или индекс USB-камеры",
#     )
#
#     args = parser.parse_args()
#
#     config = load_config()
#
#     models_cfg = config["models"]
#     general_cfg = models_cfg["general"]
#     ppe_model_cfg = models_cfg["ppe"]
#     ppe_cfg = config.get("ppe", {})
#     camera_cfg = config.get("camera", {})
#
#     # --------------------------------------------------
#     # 1. Общая модель: обнаружение людей и tracking
#     # --------------------------------------------------
#
#     general_detector = Detector(
#         model_path=general_cfg["path"],
#         confidence=float(general_cfg["confidence"]),
#         model_name="general",
#         allowed_classes={"person"},
#         use_tracking=True,
#     )
#
#     # --------------------------------------------------
#     # 2. PPE-модель: анализ crop конкретного человека
#     # --------------------------------------------------
#
#     ppe_detector = Detector(
#         model_path=ppe_model_cfg["path"],
#         confidence=float(ppe_model_cfg["confidence"]),
#         model_name="ppe",
#         allowed_classes=set(ppe_model_cfg["allowed_classes"]),
#     )
#
#     analyzer = PPEAnalyzer(
#         detector=ppe_detector,
#         min_person_height=int(
#             ppe_cfg.get("min_person_height_px", 120)
#         ),
#         crop_padding=float(
#             ppe_cfg.get("crop_padding", 0.05)
#         ),
#         min_blur_variance=float(
#             ppe_cfg.get("min_blur_variance", 20.0)
#         ),
#     )
#
#     # --------------------------------------------------
#     # 3. Движок PPE-событий
#     # --------------------------------------------------
#
#     ppe_engine = PPEEventEngine(
#         config=config,
#         analyzer=analyzer,
#     )
#
#     # --------------------------------------------------
#     # 4. Источник видео и FPS
#     # --------------------------------------------------
#
#     source = VideoSource(
#         source=args.source,
#         reconnect_sec=float(
#             camera_cfg.get("reconnect_sec", 2.0)
#         ),
#     )
#
#     fps_meter = FPSMeter(window=30)
#
#     try:
#         source.open()
#
#         fps_original = source.cap.get(cv2.CAP_PROP_FPS)
#
#         frame_delay = (
#             1.0 / fps_original
#             if fps_original > 0
#             else 0.0
#         )
#
#         window_name = "Industrial Vision - Stage 6 PPE"
#
#         cv2.namedWindow(
#             window_name,
#             cv2.WINDOW_NORMAL,
#         )
#
#         cv2.resizeWindow(
#             window_name,
#             1000,
#             650,
#         )
#
#         logger.info("Этап 6 запущен")
#         logger.info("Источник видео: %s", args.source)
#
#         # --------------------------------------------------
#         # 5. Основной цикл
#         # --------------------------------------------------
#
#         while True:
#             start_time = time.perf_counter()
#
#             try:
#                 frame = source.read()
#             except EOFError:
#                 logger.info("Воспроизведение видео завершено")
#                 break
#
#             if frame is None:
#                 continue
#
#             # Для демонстрации ограничиваем ширину кадра.
#             height, width = frame.shape[:2]
#
#             if width > 1000:
#                 new_height = int(height * (1000 / width))
#                 frame = cv2.resize(
#                     frame,
#                     (1000, new_height),
#                 )
#
#             # 5.1. Обнаруживаем людей и получаем Track ID.
#             persons = general_detector.predict(frame)
#
#             # 5.2. Проверяем СИЗ каждого человека.
#             ppe_detections = ppe_engine.process(
#                 frame=frame,
#                 persons=persons,
#             )
#
#             # 5.3. Объединяем результаты только для отображения.
#             all_detections = persons + ppe_detections
#
#             output = draw_detections(
#                 frame,
#                 all_detections,
#             )
#
#             # 5.4. Отображаем FPS.
#             fps = fps_meter.tick()
#
#             cv2.putText(
#                 output,
#                 f"FPS: {fps:.2f}",
#                 (20, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 1.0,
#                 (0, 0, 255),
#                 2,
#             )
#
#             cv2.imshow(
#                 window_name,
#                 output,
#             )
#
#             # Сохраняем приблизительную скорость
#             # исходного видеофайла.
#             elapsed = time.perf_counter() - start_time
#
#             wait_ms = 1
#
#             if frame_delay > 0:
#                 wait_ms = max(
#                     1,
#                     int((frame_delay - elapsed) * 1000),
#                 )
#
#             key = cv2.waitKey(wait_ms) & 0xFF
#
#             if key == ord("q"):
#                 logger.info("Выход по нажатию Q")
#                 break
#
#     except Exception:
#         logger.exception("Ошибка при выполнении этапа 6")
#
#     finally:
#         source.close()
#         cv2.destroyAllWindows()
#         logger.info("Этап 6 завершён")
#
#
# if __name__ == "__main__":
#     main()
