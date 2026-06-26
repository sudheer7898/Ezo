import cv2
import torch
import numpy as np
from ultralytics import YOLO
from collections import deque
from scipy.spatial.distance import pdist

class CrackViT(torch.nn.Module):
    def __init__(self, input_dim=1, embed_dim=32, nhead=4): 
        super().__init__()
        self.embedding = torch.nn.Linear(input_dim, embed_dim)
        self.pos_embedding = torch.nn.Parameter(torch.zeros(1, 10, embed_dim)) 
        
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=64, 
            batch_first=True
        )
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=3) 
        self.classifier = torch.nn.Linear(embed_dim, 2)

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x[:, -1, :] 
        return self.classifier(x)


def run_final_analysis(video_path, output_path):
    yolo_model = YOLO(r"runs\segment\crack_project\medium_model_run3\weights\best.pt")
    vit_model = CrackViT() 
    vit_model.load_state_dict(torch.load(r"model\crack_vit2_cropped.pt", weights_only=True))
    vit_model.eval()

    cap = cv2.VideoCapture(video_path)
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    length_buffer = deque(maxlen=10)
    
    print("Processing video and saving results... please wait.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        results = yolo_model(frame, verbose=False, conf=0.25)
        current_length = 0
        active_box = None 

        if results[0].masks is not None:
            for i, seg in enumerate(results[0].masks.xy):
                if len(seg) > 2:
                    dists = pdist(seg)
                    if len(dists) > 0:
                        max_dist = np.max(dists)
                        if max_dist > current_length:
                            current_length = max_dist
                            active_box = results[0].boxes.xyxy[i].cpu().numpy()
        
        length_buffer.append(current_length)

        status = "Initializing..."
        color = (255, 255, 255) 
        if len(length_buffer) == 10:
            seq = torch.tensor(list(length_buffer), dtype=torch.float32).view(1, 10, 1)
            with torch.no_grad():
                output = vit_model(seq)
                prediction = torch.argmax(output, dim=1).item()
                if current_length > 50 and prediction == 1:
                    status = "ACTIVE"
                    color = (0, 0, 255) 
                elif current_length > 200:
                    status = "ACTIVE (Critical)"
                    color = (0, 0, 255)
                else:
                    status = "PASSIVE (Static)"
                    color = (0, 255, 0) 

        if active_box is not None:
            x1, y1, x2, y2 = active_box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, "Target Crack", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(frame, f"STATUS: {status}", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        cv2.putText(frame, f"CRACK LENGTH: {current_length:.1f}px", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
        
        out.write(frame)

    cap.release()
    out.release()
    print(f"Analysis complete! Video saved as: {output_path}")

if __name__ == "__main__":
    INPUT = r"New Folder\0001-1861.mp4"
    OUTPUT = r"final_result_analysis_with_boxesCropped.mp4"
    run_final_analysis(INPUT, OUTPUT)