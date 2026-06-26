
from ultralytics import YOLO

def validate_model():
    model = YOLO(r"C:\Users\Sudheer\runs\segment\crack_project\medium_model_run3\weights\best.pt")
    print("Loaded the model and preparing run evaluation metrics")
    metrics = model.val()

    print(f"Mean Average Precision (mAP@50): {metrics.seg.map50:.4f}")
    print(f"Mean Average Precision (mAP@50-95): {metrics.seg.map:.4f}")

if __name__ == '__main__':
    validate_model()