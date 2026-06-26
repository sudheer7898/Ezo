import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset

# 1. Simple Dataset Creator
class CrackSequenceDataset(Dataset):
    def __init__(self, csv_file, seq_length=10):
        df = pd.read_csv(csv_file)
        df['length_smoothed'] = df['length'].rolling(window=5, min_periods=1).mean()
        
        self.data = df['length_smoothed'].values
        self.seq_length = seq_length
        self.samples = []
        self.labels = []

        for i in range(len(self.data) - seq_length):
            seq = self.data[i:i+seq_length]
            self.samples.append(seq)
            
            growth = seq[-1] - seq[0]
            label = 1 if growth > 2.5 else 0 
            self.labels.append(label)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.float32).unsqueeze(-1), torch.tensor(self.labels[idx])

# 2. The Vision Transformer (Temporal)
class CrackViT(nn.Module):
    def __init__(self, input_dim=1, embed_dim=32, nhead=4):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 10, embed_dim)) 
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=64, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.classifier = nn.Linear(embed_dim, 2)

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x[:, -1, :] 
        return self.classifier(x)

from torch.utils.data import DataLoader, ConcatDataset

def train_vit():
    csv_files = [
            r"cropped_research_cube1.mp4crack_time_series.csv"
    ]
    
    all_datasets = []
    for f in csv_files:
        all_datasets.append(CrackSequenceDataset(f))
    
    combined_dataset = ConcatDataset(all_datasets)
    loader = DataLoader(combined_dataset, batch_size=8, shuffle=True)
    
    model = CrackViT()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Training Temporal Transformer on {len(csv_files)} datasets...")
    
    # 4. Training Loop
    for epoch in range(30): 
        epoch_loss = 0
        for seqs, labels in loader:
            outputs = model(seqs)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if epoch % 5 == 0:
            avg_loss = epoch_loss / len(loader)
            print(f"Epoch {epoch} | Avg Loss: {avg_loss:.4f}")
    
    # 5. Save final model
    save_path = r"model\crack_vit2_cropped.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete! Model saved to {save_path}")

if __name__ == "__main__":
    train_vit()