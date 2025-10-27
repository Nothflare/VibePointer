import torch
import torch.nn as nn
import numpy as np
import pickle
import math
import os
import sys
import pyautogui
import time

try:
    import psutil
except ImportError:
    psutil = None

# Import model definitions
try:
    from train_model import MouseMovementMLP, INPUT_DIM, OUTPUT_DIM, NOISE_DIM
except ImportError:
    print("Error: Unable to import train_model.py")
    exit()

# --- Environment Optimization ---
DEVICE = torch.device("cpu")
torch.set_num_threads(1)
torch.set_grad_enabled(False)

if psutil:
    try:
        p = psutil.Process(os.getpid())
        available_cpus = psutil.cpu_count(logical=False)
        if available_cpus and available_cpus > 0:
            p.cpu_affinity([0])
    except Exception:
        pass

# Configuration
from screeninfo import get_monitors
monitor = get_monitors()[0]
SCREEN_WIDTH = monitor.width
SCREEN_HEIGHT = monitor.height

TARGET_RADIUS = 15
POLLING_RATE = 125
DELTA_T = 1.0 / POLLING_RATE

# Model paths
OPTIMIZED_MODEL_PATH = 'mouse_mlp_optimized_fused_qdyn_jit.pt'
STUDENT_OPTIMIZED_PATH = 'mouse_mlp_student_optimized.pt'
MODEL_PATH = 'mouse_mlp_model.pth'
STUDENT_MODEL_PATH = 'mouse_mlp_student.pth'
SCALER_PATH = 'mouse_scaler.pkl'

NOISE_SCALE = 0.3

# Optimized model class
class OptimizedMouseMovementMLP(nn.Module):
    def __init__(self, input_dim, output_dim, noise_dim):
        super(OptimizedMouseMovementMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim + noise_dim, 256)
        self.layer2 = nn.Linear(256, 512)
        self.layer3 = nn.Linear(512, 256)
        self.output_layer = nn.Linear(256, output_dim)
        self.activation = nn.Hardswish()
    
    def forward(self, x, z, progress):
        noise_scale = (1.0 - progress) ** 2
        z = z * noise_scale.unsqueeze(-1)
        x = torch.cat((x, z), dim=-1)
        x = self.activation(self.layer1(x))
        x = self.activation(self.layer2(x))
        x = self.activation(self.layer3(x))
        x = self.output_layer(x)
        return x

class MouseControlAPI:
    def __init__(self, use_student=False, use_optimized=True):
        """Initialize the mouse control API
        
        Args:
            use_student: Whether to use student model (faster but slightly less accurate)
            use_optimized: Whether to use optimized model (recommended)
        """
        self.device = DEVICE
        self.model = None
        self.scaler_X = None
        self.scaler_Y = None
        self.is_optimized = False
        
        # Disable pyautogui failsafe for smooth movement
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = False
        
        # Load model
        self._load_model(use_student, use_optimized)
        
        if self.model is None:
            raise RuntimeError("Failed to load any model. Please train a model first.")
    
    def _load_model(self, use_student, use_optimized):
        """Load model"""
        model_priority = [
            (STUDENT_OPTIMIZED_PATH, True, True, "Student (Optimized)"),
            (OPTIMIZED_MODEL_PATH, True, False, "Teacher (Optimized)"),
            (STUDENT_MODEL_PATH, False, True, "Student (Original)"),
            (MODEL_PATH, False, False, "Teacher (Original)")
        ]
        
        for model_path, is_optimized, is_student, model_desc in model_priority:
            if use_student != is_student:
                continue
            if use_optimized != is_optimized:
                continue
            if not os.path.exists(model_path):
                continue
            
            try:
                if is_optimized:
                    self.model = torch.jit.load(model_path, map_location=self.device)
                    self.model.eval()
                    self.is_optimized = True
                    print(f"✓ Loaded {model_desc}")
                    return
                else:
                    if is_student:
                        try:
                            from distill_model import StudentMouseMovementMLP, STUDENT_HIDDEN_DIMS
                            self.model = StudentMouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM, STUDENT_HIDDEN_DIMS)
                        except ImportError:
                            continue
                    else:
                        self.model = MouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
                    
                    self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                    self.model.to(self.device)
                    self.model.eval()
                    
                    if not os.path.exists(SCALER_PATH):
                        continue
                    
                    with open(SCALER_PATH, 'rb') as f:
                        scalers = pickle.load(f)
                    
                    self.scaler_X = scalers['scaler_X']
                    self.scaler_Y = scalers['scaler_Y']
                    self.is_optimized = False
                    print(f"✓ Loaded {model_desc}")
                    return
            
            except Exception as e:
                print(f"Failed to load {model_desc}: {e}")
                continue
    
    def _predict_velocity(self, state, noise_scale=1.0):
        """Predict next velocity"""
        progress = state[-1]
        progress_tensor = torch.tensor([progress], dtype=torch.float32, device=self.device)
        noise = torch.randn(1, NOISE_DIM, device=self.device) * noise_scale
        
        if self.is_optimized:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            predicted_velocity_tensor = self.model(state_tensor, noise, progress_tensor)
            return predicted_velocity_tensor.cpu().numpy().flatten()
        else:
            state_np = np.array(state, dtype=np.float32).reshape(1, -1)
            state_scaled = self.scaler_X.transform(state_np)
            state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(self.device)
            
            with torch.no_grad():
                predicted_velocity_scaled = self.model(state_tensor, noise, progress_tensor)
            
            predicted_velocity = self.scaler_Y.inverse_transform(predicted_velocity_scaled.cpu().numpy())
            return predicted_velocity.flatten()
    
    def move_to(self, target_x, target_y, max_time=5.0, verbose=False):
        """Move mouse to target coordinates using ML model
        
        Args:
            target_x: Target X coordinate
            target_y: Target Y coordinate
            max_time: Maximum time allowed (seconds)
            verbose: Print debug information
        
        Returns:
            dict: Movement statistics including success, steps, time, final_error
        """
        # Get current position
        current_pos = pyautogui.position()
        current_x = float(current_pos[0])
        current_y = float(current_pos[1])
        current_vx = 0.0
        current_vy = 0.0
        
        start_pos = (current_x, current_y)
        target_pos = (float(target_x), float(target_y))
        
        # Boundary check
        target_pos = (
            max(0.0, min(float(SCREEN_WIDTH), target_pos[0])),
            max(0.0, min(float(SCREEN_HEIGHT), target_pos[1]))
        )
        
        step_count = 0
        max_steps = int(max_time * POLLING_RATE)
        replan_count = 0
        low_speed_counter = 0
        last_distance = float('inf')
        
        start_time = time.time()
        
        while step_count < max_steps:
            # Calculate distance and direction
            dist_to_target = math.sqrt((target_pos[0] - current_x)**2 + (target_pos[1] - current_y)**2)
            dir_x = (target_pos[0] - current_x) / (dist_to_target + 1e-6)
            dir_y = (target_pos[1] - current_y) / (dist_to_target + 1e-6)
            
            # Calculate progress
            initial_dist = math.sqrt((target_pos[0] - start_pos[0])**2 + (target_pos[1] - start_pos[1])**2)
            progress = 1.0 - (dist_to_target / (initial_dist + 1e-6))
            progress = max(0.0, min(1.0, progress))
            
            # Build state
            state = [
                current_x, current_y, current_vx, current_vy,
                start_pos[0], start_pos[1], target_pos[0], target_pos[1],
                dist_to_target, dir_x, dir_y, progress
            ]
            
            # Predict velocity
            next_vx, next_vy = self._predict_velocity(state, NOISE_SCALE)
            
            # Update position
            current_x += next_vx * DELTA_T
            current_y += next_vy * DELTA_T
            current_vx = next_vx
            current_vy = next_vy
            step_count += 1
            
            # Boundary check
            current_x = max(0.0, min(float(SCREEN_WIDTH), current_x))
            current_y = max(0.0, min(float(SCREEN_HEIGHT), current_y))
            
            # Move real mouse
            pyautogui.moveTo(int(current_x), int(current_y), _pause=False)
            
            # Check distance
            dist = math.sqrt((current_x - target_pos[0])**2 + (current_y - target_pos[1])**2)
            velocity_mag = math.sqrt(current_vx**2 + current_vy**2)
            
            # Replan mechanism
            should_replan = False
            replan_reason = ""
            
            if velocity_mag < 10 and dist > 45:
                low_speed_counter += 1
                if low_speed_counter >= 20:
                    should_replan = True
                    replan_reason = "Low speed"
            else:
                low_speed_counter = 0
            
            if dist > last_distance + 50 and dist > 60:
                should_replan = True
                replan_reason = "Deviating"
            
            if step_count > POLLING_RATE * 3.5 and dist > TARGET_RADIUS * 3:
                should_replan = True
                replan_reason = "Timeout approaching"
            
            if step_count > POLLING_RATE * 2 and TARGET_RADIUS < dist < TARGET_RADIUS * 2.5 and velocity_mag < 20:
                should_replan = True
                replan_reason = "Hovering"
            
            if should_replan and step_count > 20 and replan_count < 3:
                if verbose:
                    print(f"  → Replan ({replan_reason}): dist={dist:.1f}px, speed={velocity_mag:.1f}")
                start_pos = (current_x, current_y)
                current_vx = 0.0
                current_vy = 0.0
                step_count = 0
                low_speed_counter = 0
                last_distance = float('inf')
                replan_count += 1
                continue
            
            last_distance = dist
            
            # Stop conditions
            if dist <= 5 or (dist <= TARGET_RADIUS and velocity_mag < 50):
                elapsed_time = time.time() - start_time
                if verbose:
                    print(f"✓ Reached target in {step_count} steps ({elapsed_time:.3f}s), error={dist:.1f}px")
                return {
                    'success': True,
                    'steps': step_count,
                    'time': elapsed_time,
                    'final_error': dist,
                    'replans': replan_count
                }
            
            # Small delay to maintain polling rate
            time.sleep(DELTA_T)
        
        # Timeout
        elapsed_time = time.time() - start_time
        final_dist = math.sqrt((current_x - target_pos[0])**2 + (current_y - target_pos[1])**2)
        if verbose:
            print(f"✗ Timeout after {max_time}s, final error={final_dist:.1f}px")
        return {
            'success': False,
            'steps': step_count,
            'time': elapsed_time,
            'final_error': final_dist,
            'replans': replan_count
        }
    
    def move_relative(self, dx, dy, max_time=5.0, verbose=False):
        """Move mouse relative to current position
        
        Args:
            dx: X offset
            dy: Y offset
            max_time: Maximum time allowed (seconds)
            verbose: Print debug information
        
        Returns:
            dict: Movement statistics
        """
        current_pos = pyautogui.position()
        target_x = current_pos[0] + dx
        target_y = current_pos[1] + dy
        return self.move_to(target_x, target_y, max_time, verbose)


# Simple example usage
if __name__ == '__main__':
    print("="*60)
    print("Mouse Control API - Example Usage")
    print("="*60)
    
    # Initialize API (using optimized student model by default)
    api = MouseControlAPI(use_student=True, use_optimized=True)
    
    print("\nAPI ready! Starting test in 3 seconds...")
    time.sleep(3)
    
    # Example 1: Move to center of screen
    print("\n[Test 1] Moving to screen center...")
    result = api.move_to(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2, verbose=True)
    print(f"Result: {result}")
    
    time.sleep(1)
    
    # Example 2: Move to top-left corner
    print("\n[Test 2] Moving to top-left...")
    result = api.move_to(100, 100, verbose=True)
    print(f"Result: {result}")
    
    time.sleep(1)
    
    # Example 3: Move relative
    print("\n[Test 3] Moving relative (+500, +300)...")
    result = api.move_relative(500, 300, verbose=True)
    print(f"Result: {result}")
    
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)
