from ultralytics import YOLO

model = YOLO("models/bestspill2.pt")

print("Классы модели:")
print(model.names)