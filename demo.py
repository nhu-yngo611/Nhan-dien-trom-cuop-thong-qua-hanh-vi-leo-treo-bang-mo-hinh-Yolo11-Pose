from ultralytics import YOLO

# Khởi tạo mô hình YOLOv11 phiên bản Nano (Pose Estimation)
model = YOLO("yolo11n-pose.pt")

# Thực hiện dự đoán thời gian thực trên một luồng video đầu vào
results = model(source="camera_test.mp4", conf=0.5, stream=True)