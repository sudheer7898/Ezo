import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from scipy.spatial.distance import pdist

def extract_time_series(video_path, model_path):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    results_list = []
    frame_idx = 0

    print("Extracting features... identifying crack tips.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        results = model(frame, verbose=False, imgsz=640, conf=0.25)
        
        crack_length = 0
        crack_area = 0

        if results[0].masks is not None:
            for seg in results[0].masks.xy:
                if len(seg) > 2:
                    crack_area += cv2.contourArea(seg.astype(np.float32))
                    
                    dists = pdist(seg)
                    if len(dists) > 0:
                        crack_length = max(crack_length, np.max(dists))

        results_list.append({
            "frame": frame_idx,
            "area": crack_area,
            "length": crack_length
        })
        
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames... Current Length: {crack_length:.2f}")
        
        frame_idx += 1

    cap.release()
    df = pd.DataFrame(results_list)
    df.to_csv(r"cropped_research_cube1.mp4crack_time_series.csv", index=False)
    print("Done! CSV saved as 'crack_time_series3.csv'")

if __name__ == "__main__":
    VIDEO_PATH = r"cropped_research_cube1.mp4"
    MODEL_PATH = r"runs\segment\crack_project\medium_model_run3\weights\best.pt"
    extract_time_series(VIDEO_PATH, MODEL_PATH)