import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Configuration
FILE_PATH = 'mouse_trajectories.csv'
MODEL_SAVE_PATH = 'mouse_mlp_model.pth'
SCALER_SAVE_PATH = 'mouse_scaler.pkl'
POLLING_RATE = 125
DELTA_T = 1.0 / POLLING_RATE

NOISE_DIM = 8
INPUT_DIM = 12
OUTPUT_DIM = 2
BATCH_SIZE = 128
EPOCHS = 600
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True
GRADIENT_ACCUMULATION_STEPS = 2
EARLY_STOPPING_PATIENCE = 80
MIN_DELTA = 1e-4
WEIGHT_EXPONENT = 2.0
MIN_WEIGHT = 0.5

def preprocess_data(df):
    print("Starting data preprocessing...")
    df_processed = []
    for segment_id in df['segment_id'].unique():
        segment = df[df['segment_id'] == segment_id].copy()

        # Calculate position differences
        segment['dx'] = segment['x'].diff()
        segment['dy'] = segment['y'].diff()

        # Calculate speed (using fixed DELTA_T, meeting simulated mouse refresh rate requirements)
        segment['vx'] = segment['dx'] / DELTA_T
        segment['vy'] = segment['dy'] / DELTA_T

        segment['next_vx'] = segment['vx'].shift(-1)
        segment['next_vy'] = segment['vy'].shift(-1)

        df_processed.append(segment)

    df = pd.concat(df_processed)

    df = df.dropna()


    initial_len = len(df)
    velocity_magnitude = np.sqrt(df['vx']**2 + df['vy']**2)
    df = df[velocity_magnitude > 0.2].copy()
    print(f"Removed low-speed/zero-speed points. Removed {initial_len - len(df)} rows.")
    
    df['dist_to_target'] = np.sqrt((df['end_x'] - df['x'])**2 + (df['end_y'] - df['y'])**2)
    df['dir_x'] = (df['end_x'] - df['x']) / (df['dist_to_target'] + 1e-6)
    df['dir_y'] = (df['end_y'] - df['y']) / (df['dist_to_target'] + 1e-6)
    
    initial_dist = np.sqrt((df['end_x'] - df['start_x'])**2 + (df['end_y'] - df['start_y'])**2)
    df['progress'] = 1.0 - (df['dist_to_target'] / (initial_dist + 1e-6))
    df['progress'] = df['progress'].clip(0, 1)

    return df

# 2. PyTorch dataset
class MouseTrajectoryDataset(Dataset):
    def __init__(self, data, scaler_X=None, scaler_Y=None, training=False, input_noise_std=0.05):
        self.features = [
            'x', 'y', 'vx', 'vy',
            'start_x', 'start_y', 'end_x', 'end_y',
            'dist_to_target', 'dir_x', 'dir_y', 'progress'
        ]
        self.labels = ['next_vx', 'next_vy']

        X = data[self.features].values
        Y = data[self.labels].values

        # Data standardization (only for input X)
        if scaler_X is None:
            self.scaler_X = StandardScaler()
            X = self.scaler_X.fit_transform(X)
        else:
            self.scaler_X = scaler_X
            X = self.scaler_X.transform(X)
            
        if scaler_Y is None:
            self.scaler_Y = StandardScaler()
            Y = self.scaler_Y.fit_transform(Y)
        else:
            self.scaler_Y = scaler_Y
            Y = self.scaler_Y.transform(Y)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        
        # Save original progress for calculating loss weights and noise scheduling
        self.raw_progress = torch.tensor(data['progress'].values, dtype=torch.float32)
        
        # DAgger related parameters
        self.training = training
        self.input_noise_std = input_noise_std  # Noise standard deviation in standardized space

    def save_scalers(self):
        with open(SCALER_SAVE_PATH, 'wb') as f:
            pickle.dump({'scaler_X': self.scaler_X, 'scaler_Y': self.scaler_Y}, f)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx].clone()  # Clone to avoid modifying original data
        Y = self.Y[idx]
        progress = self.raw_progress[idx]
        
        # Key step: add state noise (simulate DAgger - against accumulated error)
        # This simulates the biased state the model may encounter during inference, improving robustness
        if self.training and self.input_noise_std > 0:
            noise_x = torch.randn_like(X) * self.input_noise_std
            X = X + noise_x
        
        # Return features, labels, real-time generated noise Z, and progress
        noise = torch.randn(NOISE_DIM)
        return X, Y, noise, progress

# 3. Model definition (MLP with Noise input and Residual Connections)
class MouseMovementMLP(nn.Module):
    def __init__(self, input_dim, output_dim, noise_dim):
        super(MouseMovementMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim + noise_dim, 256)
        self.layer2 = nn.Linear(256, 512)
        self.layer3 = nn.Linear(512, 256)
        self.output_layer = nn.Linear(256, output_dim)
        self.activation = nn.Hardswish()
        self.dropout = nn.Dropout(0.2)
        self.batch_norm1 = nn.BatchNorm1d(256)
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.batch_norm3 = nn.BatchNorm1d(256)

    def forward(self, x, z, progress=None):
        if progress is not None:
            noise_scale = (1.0 - progress) ** 2
            z = z * noise_scale.unsqueeze(-1)
        x_input = torch.cat((x, z), dim=-1)
        
        x1 = self.layer1(x_input)
        x1 = self.batch_norm1(x1)
        x1 = self.activation(x1)
        x1 = self.dropout(x1)
        
        x2 = self.layer2(x1)
        x2 = self.batch_norm2(x2)
        x2 = self.activation(x2)
        x2 = self.dropout(x2)
        
        x3 = self.layer3(x2)
        x3 = self.batch_norm3(x3)
        x3 = x3 + x1
        x3 = self.activation(x3)
        
        x = self.output_layer(x3)
        return x

# 4. Training function
def train_model(train_loader, val_loader, model, optimizer, epochs):
    criterion = nn.SmoothL1Loss(reduction='none', beta=1.0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    use_amp = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-6
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    print(f"Starting training, using device: {device}...")
    if use_amp:
        print("Using mixed precision training (AMP) acceleration")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        for batch_idx, (inputs, labels, noise, progress) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            noise = noise.to(device, non_blocking=True)
            progress = progress.to(device, non_blocking=True)
            
            weights = MIN_WEIGHT + (progress ** WEIGHT_EXPONENT)
            weights = weights.unsqueeze(-1).expand_as(labels)

            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs, noise, progress)
                    loss_elements = criterion(outputs, labels)
                    loss = loss / GRADIENT_ACCUMULATION_STEPS
                
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                # Standard training
                outputs = model(inputs, noise, progress)
                loss_elements = criterion(outputs, labels)
                weighted_loss = loss_elements * weights
                loss = weighted_loss.sum() / weights.sum()
                loss = loss / GRADIENT_ACCUMULATION_STEPS
                loss.backward()
                
                if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                    optimizer.step()
                    optimizer.zero_grad()

            train_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

        # Validation loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels, noise, progress in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                noise = noise.to(device, non_blocking=True)
                progress = progress.to(device, non_blocking=True)
                
                weights = MIN_WEIGHT + (progress ** WEIGHT_EXPONENT)
                weights = weights.unsqueeze(-1).expand_as(labels)
                
                if use_amp:
                    with torch.amp.autocast('cuda'):
                        outputs = model(inputs, noise, progress)
                        loss_elements = criterion(outputs, labels)
                        weighted_loss = loss_elements * weights
                        loss = weighted_loss.sum() / weights.sum()
                else:
                    outputs = model(inputs, noise, progress)
                    loss_elements = criterion(outputs, labels)
                    weighted_loss = loss_elements * weights
                    loss = weighted_loss.sum() / weights.sum()
                    
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        
        scheduler.step(avg_val_loss)
        cosine_scheduler.step(epoch)
        
        if avg_val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict().copy()
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {avg_val_loss:.4f} *** New best ***')
        else:
            epochs_no_improve += 1
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {avg_val_loss:.4f} (No improvement: {epochs_no_improve}/{EARLY_STOPPING_PATIENCE})')
        
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f'\nEarly stopping triggered! Validation loss has not improved for {EARLY_STOPPING_PATIENCE} epochs.')
            print(f'Best validation loss: {best_val_loss:.4f}')
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f'\nTraining completed, using best model (validation loss: {best_val_loss:.4f})')
    else:
        print('\nTraining completed.')
    
    torch.save(model.state_dict(), MODEL_SAVE_PATH)

if __name__ == '__main__':
    if not os.path.exists(FILE_PATH):
        print(f"Error: {FILE_PATH} not found. Please run collect_data.py first.")
        exit()
        
    df = pd.read_csv(FILE_PATH)
    df_processed = preprocess_data(df)
    
    if len(df_processed) < 500:
        print("Warning: Data volume after preprocessing is small, suggest collecting more data to improve model performance.")

    # Split dataset
    train_data, val_data = train_test_split(df_processed, test_size=0.2, random_state=42)

    # Create datasets and loaders
    # Training set enables DAgger noise injection to improve robustness to accumulated error
    train_dataset = MouseTrajectoryDataset(train_data, training=True, input_noise_std=0.05)
    train_dataset.save_scalers()
    val_dataset = MouseTrajectoryDataset(val_data, scaler_X=train_dataset.scaler_X, 
                                         scaler_Y=train_dataset.scaler_Y, training=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, 
                              persistent_workers=True if NUM_WORKERS > 0 else False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
                           persistent_workers=True if NUM_WORKERS > 0 else False)

    # Initialize model and optimizer
    model = MouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
    # Use AdamW optimizer for better generalization (decoupled weight decay)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    train_model(train_loader, val_loader, model, optimizer, EPOCHS)