from ultralytics import YOLO

def train_model():
    model = YOLO("yolo11n-seg.pt") 

    results = model.train(
        data=r"C:\Users\Sudheer\OneDrive\Desktop\cshm10\crack-seg\crack-seg.yaml", 
        epochs=100, 
        imgsz=640,
        workers=4  
    )

if __name__ == '__main__':
    train_model()

# Mean Average Precision (mAP@50): 0.6686

# Mean Average Precision (mAP@50-95): 0.2241