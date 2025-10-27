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

# Import original model configuration
from train_model import (
    FILE_PATH, SCALER_SAVE_PATH, POLLING_RATE, DELTA_T,
    NOISE_DIM, INPUT_DIM, OUTPUT_DIM,
    preprocess_data, MouseTrajectoryDataset, MouseMovementMLP
)

# Distillation configuration
TEACHER_MODEL_PATH = 'mouse_mlp_model.pth'
STUDENT_MODEL_PATH = 'mouse_mlp_student.pth'
DISTILLED_MODEL_PATH = 'mouse_mlp_distilled.pth'

# Student model hyperparameters (smaller network)
STUDENT_HIDDEN_DIMS = [128, 128, 64]
BATCH_SIZE = 128
EPOCHS = 400
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True

TEMPERATURE = 3.0
ALPHA = 0.7

EARLY_STOPPING_PATIENCE = 60
MIN_DELTA = 1e-4

WEIGHT_EXPONENT = 2.0
MIN_WEIGHT = 0.5


# Student model definition (smaller network structure with residual connections)
class StudentMouseMovementMLP(nn.Module):
    def __init__(self, input_dim, output_dim, noise_dim, hidden_dims=[128, 128, 64]):
        super(StudentMouseMovementMLP, self).__init__()
        self.input_dim = input_dim
        self.noise_dim = noise_dim
        
        self.layer1 = nn.Linear(input_dim + noise_dim, hidden_dims[0])
        self.layer2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.layer3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.output_layer = nn.Linear(hidden_dims[2], output_dim)
        
        self.activation = nn.Hardswish()
        self.dropout = nn.Dropout(0.15)  # Slightly lower dropout
        self.batch_norm1 = nn.BatchNorm1d(hidden_dims[0])
        self.batch_norm2 = nn.BatchNorm1d(hidden_dims[1])
        self.batch_norm3 = nn.BatchNorm1d(hidden_dims[2])
    
    def forward(self, x, z, progress=None):
        if progress is not None:
            noise_scale = (1.0 - progress) ** 2
            z = z * noise_scale.unsqueeze(-1)
        
        x_input = torch.cat((x, z), dim=-1)
        
        x1 = self.layer1(x_input)
        x1 = self.batch_norm1(x1)
        x1 = self.activation(x1)
        x1 = self.dropout(x1)
        
        # Layer 2 (note: residual connection only if dimensions match)
        x2 = self.layer2(x1)
        x2 = self.batch_norm2(x2)
        if x2.shape == x1.shape:
            x2 = x2 + x1
        x2 = self.activation(x2)
        x2 = self.dropout(x2)
        
        x3 = self.layer3(x2)
        x3 = self.batch_norm3(x3)
        x3 = self.activation(x3)
        
        x = self.output_layer(x3)
        return x


# Distillation loss function
class DistillationLoss(nn.Module):
    def __init__(self, temperature=3.0, alpha=0.7):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.loss_fn = nn.SmoothL1Loss(reduction='none', beta=1.0)
    
    def forward(self, student_output, teacher_output, true_labels, weights=None):
        """Calculate distillation loss combining soft target and hard target"""
        soft_student = student_output / self.temperature
        soft_teacher = teacher_output / self.temperature
        
        distillation_loss = self.loss_fn(soft_student, soft_teacher.detach())
        
        hard_loss = self.loss_fn(student_output, true_labels)
        
        if weights is not None:
            distillation_loss = distillation_loss * weights
            hard_loss = hard_loss * weights
            # Calculate weighted average
            distillation_loss = distillation_loss.sum() / weights.sum()
            hard_loss = hard_loss.sum() / weights.sum()
        else:
            distillation_loss = distillation_loss.mean()
            hard_loss = hard_loss.mean()
        
        total_loss = (self.alpha * (self.temperature ** 2) * distillation_loss + 
                     (1 - self.alpha) * hard_loss)
        
        return total_loss, distillation_loss, hard_loss


def load_teacher_model(device):
    """Load teacher model"""
    print("\nLoading teacher model...")
    if not os.path.exists(TEACHER_MODEL_PATH):
        print(f"Error: Teacher model not found at {TEACHER_MODEL_PATH}")
        print("Please run train_model.py first.")
        return None
    
    teacher = MouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
    teacher.load_state_dict(torch.load(TEACHER_MODEL_PATH, map_location=device))
    teacher.to(device)
    teacher.eval()  # Teacher model always in evaluation mode    # Freeze teacher model parameters
    for param in teacher.parameters():
        param.requires_grad = False
    
    print("✓ Teacher model loaded and frozen")
    
    # Print model parameter comparison
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"Teacher model parameters: {teacher_params:,}")
    
    return teacher


def train_student_with_distillation(train_loader, val_loader, teacher, student, optimizer, epochs, device):
    """Train student model using knowledge distillation"""
    
    distillation_criterion = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    
    # Use mixed precision training for acceleration
    use_amp = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15, min_lr=1e-6
    )
    # Add cosine annealing scheduler for better convergence
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=40, T_mult=2, eta_min=1e-6
    )
    
    # Early stopping
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    print(f"\nStarting knowledge distillation training...")
    print(f"Temperature: {TEMPERATURE}, Alpha: {ALPHA}")
    print(f"Device: {device}")
    if use_amp:
        print("Using mixed precision training")
    
    for epoch in range(epochs):
        student.train()
        teacher.eval()  # Ensure teacher model is always in evaluation mode
        
        train_total_loss = 0.0
        train_distill_loss = 0.0
        train_hard_loss = 0.0
        
        for batch_idx, (inputs, labels, noise, progress) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            noise = noise.to(device, non_blocking=True)
            progress = progress.to(device, non_blocking=True)
            
            # Calculate sample weights
            weights = MIN_WEIGHT + (progress ** WEIGHT_EXPONENT)
            weights = weights.unsqueeze(-1).expand_as(labels)
            
            optimizer.zero_grad()
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    # Student model forward pass
                    student_output = student(inputs, noise, progress)
                    
                    # Teacher model forward pass (no gradient calculation)
                    with torch.no_grad():
                        teacher_output = teacher(inputs, noise, progress)
                    
                    # Calculate distillation loss
                    total_loss, distill_loss, hard_loss = distillation_criterion(
                        student_output, teacher_output, labels, weights
                    )
                
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard training
                student_output = student(inputs, noise, progress)
                
                with torch.no_grad():
                    teacher_output = teacher(inputs, noise, progress)
                
                total_loss, distill_loss, hard_loss = distillation_criterion(
                    student_output, teacher_output, labels, weights
                )
                
                total_loss.backward()
                optimizer.step()
            
            train_total_loss += total_loss.item()
            train_distill_loss += distill_loss.item()
            train_hard_loss += hard_loss.item()
        
        # Validation
        student.eval()
        val_total_loss = 0.0
        val_distill_loss = 0.0
        val_hard_loss = 0.0
        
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
                        student_output = student(inputs, noise, progress)
                        teacher_output = teacher(inputs, noise, progress)
                        total_loss, distill_loss, hard_loss = distillation_criterion(
                            student_output, teacher_output, labels, weights
                        )
                else:
                    student_output = student(inputs, noise, progress)
                    teacher_output = teacher(inputs, noise, progress)
                    total_loss, distill_loss, hard_loss = distillation_criterion(
                        student_output, teacher_output, labels, weights
                    )
                
                val_total_loss += total_loss.item()
                val_distill_loss += distill_loss.item()
                val_hard_loss += hard_loss.item()
        
        avg_val_loss = val_total_loss / len(val_loader)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        cosine_scheduler.step(epoch)
        
        # Early stopping
        if avg_val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = student.state_dict().copy()
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}]')
                print(f'  Train - Total: {train_total_loss/len(train_loader):.4f}, '
                      f'Distill: {train_distill_loss/len(train_loader):.4f}, '
                      f'Hard: {train_hard_loss/len(train_loader):.4f}')
                print(f'  Val   - Total: {avg_val_loss:.4f}, '
                      f'Distill: {val_distill_loss/len(val_loader):.4f}, '
                      f'Hard: {val_hard_loss/len(val_loader):.4f} *** New best ***')
        else:
            epochs_no_improve += 1
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}]')
                print(f'  Train - Total: {train_total_loss/len(train_loader):.4f}')
                print(f'  Val   - Total: {avg_val_loss:.4f} '
                      f'(No improvement: {epochs_no_improve}/{EARLY_STOPPING_PATIENCE})')
        
        # Early stopping
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f'\nEarly stopping triggered!')
            print(f'Best validation loss: {best_val_loss:.4f}')
            break
    
    # Restore best model
    if best_model_state is not None:
        student.load_state_dict(best_model_state)
        print(f'\nDistillation completed! Best validation loss: {best_val_loss:.4f}')
    
    return student


def main():
    print("="*60)
    print("Knowledge Distillation - Training Lightweight Student Model")
    print("="*60)
    
    try:
        print("\n[DEBUG] Checking files...")
        # Check data and teacher model
        print(f"[DEBUG] Checking {FILE_PATH}...")
        if not os.path.exists(FILE_PATH):
            print(f"Error: {FILE_PATH} not found. Please run collect_data.py first.")
            return
        print(f"[DEBUG] ✓ {FILE_PATH} exists")
        
        print(f"[DEBUG] Checking {TEACHER_MODEL_PATH}...")
        if not os.path.exists(TEACHER_MODEL_PATH):
            print(f"Error: {TEACHER_MODEL_PATH} not found. Please run train_model.py first.")
            return
        print(f"[DEBUG] ✓ {TEACHER_MODEL_PATH} exists")
        
        print(f"[DEBUG] Checking {SCALER_SAVE_PATH}...")
        if not os.path.exists(SCALER_SAVE_PATH):
            print(f"Error: {SCALER_SAVE_PATH} not found. Please run train_model.py first.")
            return
        print(f"[DEBUG] ✓ {SCALER_SAVE_PATH} exists")
    except Exception as e:
        print(f"Error during initialization: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Device
    print("\n[DEBUG] Setting up device...")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nUsing device: {device}")
    except Exception as e:
        print(f"Error setting up device: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Load data
    print("\nLoading and preprocessing data...")
    try:
        df = pd.read_csv(FILE_PATH)
        df_processed = preprocess_data(df)
        print(f"Data loaded: {len(df_processed)} samples")
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Split dataset
    try:
        train_data, val_data = train_test_split(df_processed, test_size=0.2, random_state=42)
    except Exception as e:
        print(f"Error splitting data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create dataset (using same scalers)
    try:
        with open(SCALER_SAVE_PATH, 'rb') as f:
            scalers = pickle.load(f)
    except Exception as e:
        print(f"Error loading scalers: {e}")
        import traceback
        traceback.print_exc()
        return
    
    train_dataset = MouseTrajectoryDataset(
        train_data, 
        scaler_X=scalers['scaler_X'],
        scaler_Y=scalers['scaler_Y'],
        training=True, 
        input_noise_std=0.05
    )
    val_dataset = MouseTrajectoryDataset(
        val_data,
        scaler_X=scalers['scaler_X'],
        scaler_Y=scalers['scaler_Y'],
        training=False
    )
    
    try:
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
            persistent_workers=True if NUM_WORKERS > 0 else False
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
            persistent_workers=True if NUM_WORKERS > 0 else False
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Load teacher model
    teacher = load_teacher_model(device)
    if teacher is None:
        return
    
    # Create student model
    print("\nCreating student model...")
    student = StudentMouseMovementMLP(
        INPUT_DIM, OUTPUT_DIM, NOISE_DIM, 
        hidden_dims=STUDENT_HIDDEN_DIMS
    )
    student.to(device)
    
    student_params = sum(p.numel() for p in student.parameters())
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"Student model parameters: {student_params:,}")
    print(f"Parameter reduction: {((teacher_params - student_params) / teacher_params * 100):.1f}%")
    
    # Optimizer (use AdamW for better generalization)
    optimizer = optim.AdamW(student.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Training
    student = train_student_with_distillation(
        train_loader, val_loader, teacher, student, optimizer, EPOCHS, device
    )
    
    # Save student model
    torch.save(student.state_dict(), STUDENT_MODEL_PATH)
    print(f"\n✓ Student model saved to {STUDENT_MODEL_PATH}")
    
    teacher_size = os.path.getsize(TEACHER_MODEL_PATH) / (1024*1024)
    student_size = os.path.getsize(STUDENT_MODEL_PATH) / (1024*1024)
    print(f"\nModel size comparison:")
    print(f"  Teacher: {teacher_size:.4f} MB")
    print(f"  Student: {student_size:.4f} MB")
    print(f"  Reduction: {((teacher_size - student_size) / teacher_size * 100):.1f}%")
    
    print("\n" + "="*60)
    print("Next steps:")
    print("1. Run: python optimize_model.py --student")
    print("   (to create optimized version of student model)")
    print("2. Test the distilled model in visualize_prediction.py")
    print("="*60)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"FATAL ERROR: {e}")
        print(f"{'='*60}")
        import traceback
        traceback.print_exc()
        import sys
        sys.exit(1)
