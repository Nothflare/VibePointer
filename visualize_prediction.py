import pygame
import random
import torch
import torch.nn as nn
import numpy as np
import pickle
import math
import os
import sys

try:
    import psutil  # pip install psutil
except ImportError:
    psutil = None
    print("Warning: psutil not installed. CPU affinity optimization will be skipped.")
    print("Install with: pip install psutil")

# Must import model definition from training script
# Ensure train_model.py is in the same directory
try:
    from train_model import MouseMovementMLP, INPUT_DIM, OUTPUT_DIM, NOISE_DIM
except ImportError:
    print("Error: Unable to import train_model.py. Please ensure the file is in the same directory.")
    exit()

# --- Phase 1: Environment and Hardware Optimization ---
print("\n" + "="*60)
print("Environment Optimization")
print("="*60)

# 1. Force CPU usage (for small MLP, CPU is usually faster than GPU)
DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")

# 2. Limit thread count (1 thread is usually optimal for low-latency tasks)
torch.set_num_threads(1)
print(f"PyTorch threads: 1")

# 3. Set CPU affinity (bind to first physical core)
if psutil:
    try:
        p = psutil.Process(os.getpid())
        available_cpus = psutil.cpu_count(logical=False)
        if available_cpus and available_cpus > 0:
            p.cpu_affinity([0])
            print(f"CPU Affinity: {p.cpu_affinity()}")
        else:
            print("CPU Affinity: Not set (single core system)")
    except Exception as e:
        print(f"CPU Affinity: Failed to set ({e})")
else:
    print("CPU Affinity: Skipped (psutil not available)")

print("="*60 + "\n")

# Configuration (needs to be consistent with data collection settings)
# Get main screen resolution
from screeninfo import get_monitors
monitor = get_monitors()[0]  # Get main monitor
SCREEN_WIDTH = monitor.width
SCREEN_HEIGHT = monitor.height

TARGET_RADIUS = 15
POLLING_RATE = 125
DELTA_T = 1.0 / POLLING_RATE

# Model path configuration (prioritize optimized models)
OPTIMIZED_MODEL_PATH = 'mouse_mlp_optimized_fused_qdyn_jit.pt'
STUDENT_OPTIMIZED_PATH = 'mouse_mlp_student_optimized.pt'  # Student model optimized version
MODEL_PATH = 'mouse_mlp_model.pth'
STUDENT_MODEL_PATH = 'mouse_mlp_student.pth'  # Student model
SCALER_PATH = 'mouse_scaler.pkl'

# Control noise intensity during inference (can be fine-tuned to change trajectory diversity)
NOISE_SCALE = 0.3  # Reduce noise, improve accuracy

# Globally disable gradient computation to reduce framework overhead
torch.set_grad_enabled(False)

# Define optimized model classes (for loading fused models)
class OptimizedTeacherMLP(nn.Module):
    def __init__(self, input_dim, output_dim, noise_dim):
        super(OptimizedTeacherMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim + noise_dim, 256)
        self.layer2 = nn.Linear(256, 512)
        self.layer3 = nn.Linear(512, 256)
        self.output_layer = nn.Linear(256, output_dim)
        self.activation = nn.Hardswish()
    
    def forward(self, x, z, progress):
        # Noise scheduling
        noise_scale = (1.0 - progress) ** 2
        z = z * noise_scale.unsqueeze(-1)
        
        # Concatenate and forward
        x_input = torch.cat((x, z), dim=-1)
        
        # Layer 1
        x1 = self.activation(self.layer1(x_input))
        
        # Layer 2
        x2 = self.activation(self.layer2(x1))
        
        # Layer 3 with residual connection
        x3 = self.layer3(x2)
        x3 = x3 + x1  # Residual connection
        x3 = self.activation(x3)
        
        # Output
        x = self.output_layer(x3)
        return x

class OptimizedStudentMLP(nn.Module):
    def __init__(self, input_dim, output_dim, noise_dim, hidden_dims):
        super(OptimizedStudentMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim + noise_dim, hidden_dims[0])
        self.layer2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.layer3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.output_layer = nn.Linear(hidden_dims[2], output_dim)
        self.activation = nn.Hardswish()
        self.hidden_dims = hidden_dims
    
    def forward(self, x, z, progress):
        # Noise scheduling
        noise_scale = (1.0 - progress) ** 2
        z = z * noise_scale.unsqueeze(-1)
        
        # Concatenate and forward
        x_input = torch.cat((x, z), dim=-1)
        
        # Layer 1
        x1 = self.activation(self.layer1(x_input))
        
        # Layer 2 (only add residual if dimensions match)
        x2 = self.layer2(x1)
        if self.hidden_dims[1] == self.hidden_dims[0]:  # 128 == 128
            x2 = x2 + x1  # Residual connection
        x2 = self.activation(x2)
        
        # Layer 3 (no residual since 64 != 128)
        x3 = self.activation(self.layer3(x2))
        
        # Output
        x = self.output_layer(x3)
        return x

# For backward compatibility
OptimizedMouseMovementMLP = OptimizedTeacherMLP

# 1. Load model and scalers
def load_model_and_scalers():

    USE_STUDENT = '--student' in sys.argv
    USE_ORIGINAL = '--original' in sys.argv

    """Load model and scalers (prioritize optimized models, prioritize student models)"""
    # Priority: Teacher optimized > Student optimized > Teacher original > Student original
    model_priority = [
        (OPTIMIZED_MODEL_PATH, True, False, "Teacher (Optimized)"),
        (STUDENT_OPTIMIZED_PATH, True, True, "Student (Optimized)"),
        (MODEL_PATH, False, False, "Teacher (Original)"),
        (STUDENT_MODEL_PATH, False, True, "Student (Original)"),
    ]
    
    for model_path, is_optimized, is_student, model_desc in model_priority:
        if USE_STUDENT and not is_student:
            continue
        if USE_ORIGINAL and is_optimized:
            continue
        if not os.path.exists(model_path):
            continue
        
        print(f"\nAttempting to load: {model_desc}")
        print(f"Path: {model_path}")
        
        try:
            if is_optimized:
                # Load JIT optimized model
                model = torch.jit.load(model_path, map_location=DEVICE)
                model.eval()
                print(f"✓ {model_desc} loaded successfully")
                print("Note: JIT models are already compiled, skipping torch.compile")
                return model, None, None, DEVICE, True
            else:
                # Load original model
                if is_student:
                    try:
                        from distill_model import StudentMouseMovementMLP, STUDENT_HIDDEN_DIMS
                        model = StudentMouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM, STUDENT_HIDDEN_DIMS)
                    except ImportError:
                        print(f"Failed to import student model class, skipping...")
                        continue
                else:
                    model = MouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
                
                model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                model.to(DEVICE)
                model.eval()
                print(f"✓ {model_desc} loaded successfully")
                
                # Need to load scalers
                if not os.path.exists(SCALER_PATH):
                    print(f"Error: {SCALER_PATH} not found")
                    continue
                
                with open(SCALER_PATH, 'rb') as f:
                    scalers = pickle.load(f)
                
                return model, scalers['scaler_X'], scalers['scaler_Y'], DEVICE, False
        
        except Exception as e:
            print(f"Failed to load {model_desc}: {e}")
            continue
    
    # If all models fail to load
    print("\nError: No model could be loaded!")
    print("Please ensure you have:")
    print("  1. Trained a model (run train_model.py), OR")
    print("  2. Trained a student model (run distill_model.py), OR")
    print("  3. Optimized a model (run optimize_model.py)")
    return None, None, None, None, False

# 2. Inference function (updated: supports both optimized and original models)
def predict_next_velocity(model, scaler_X, scaler_Y, device, state, noise_scale=1.0, is_optimized=False):
    """Predict next velocity
    
    Args:
        model: Model (can be optimized or original model)
        scaler_X: Input scaler (not needed for optimized models)
        scaler_Y: Output scaler (not needed for optimized models)
        device: Device
        state: State vector [x, y, vx, vy, start_x, start_y, end_x, end_y, dist_to_target, dir_x, dir_y, progress]
        noise_scale: Noise scaling factor
        is_optimized: Whether using optimized model
    
    Returns:
        Predicted velocity (vx, vy)
    """
    # Extract progress for noise scheduling
    progress = state[-1]
    progress_tensor = torch.tensor([progress], dtype=torch.float32, device=device)
    
    # Generate noise Z
    noise = torch.randn(1, NOISE_DIM, device=device) * noise_scale
    
    if is_optimized:
        # Optimized model: use raw state directly (normalization fused)
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        
        # Inference (normalization/denormalization fused, computation uses INT8)
        predicted_velocity_tensor = model(state_tensor, noise, progress_tensor)
        
        # Return result directly
        return predicted_velocity_tensor.cpu().numpy().flatten()
    else:
        # Original model: needs normalization and denormalization
        state_np = np.array(state, dtype=np.float32).reshape(1, -1)
        state_scaled = scaler_X.transform(state_np)
        state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(device)
        
        # Predict
        with torch.no_grad():
            predicted_velocity_scaled = model(state_tensor, noise, progress_tensor)
        
        # Denormalize output
        predicted_velocity = scaler_Y.inverse_transform(predicted_velocity_scaled.cpu().numpy())
        return predicted_velocity.flatten()

# 3. Visualization loop
def run_visualization(model, scaler_X, scaler_Y, device, is_optimized=False):
    """Run visualization loop
    
    Args:
        model: Model
        scaler_X: Input scaler
        scaler_Y: Output scaler
        device: Device
        is_optimized: Whether using optimized model
    """
    if model is None:
        return

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.FULLSCREEN)
    pygame.display.set_caption("MLP Mouse Trajectory Prediction Visualization")
    clock = pygame.time.Clock()
    
    # Initialize font for displaying statistics
    pygame.font.init()
    font = pygame.font.SysFont('Arial', 20, bold=True)
    small_font = pygame.font.SysFont('Arial', 16)

    # Initial state
    current_x = float(SCREEN_WIDTH // 2)
    current_y = float(SCREEN_HEIGHT // 2)
    current_vx = 0.0
    current_vy = 0.0
    start_pos = (current_x, current_y)
    target_pos = generate_new_target(start_pos)

    running = True
    trajectory = []
    step_count = 0
    
    # Statistics
    total_targets = 0
    hit_targets = 0
    total_error = 0
    replan_count = 0  # Replan count
    replan_points = []  # Record replan positions
    max_replans_per_target = 3  # Maximum replans per target
    
    # Replan mechanism variables
    low_speed_counter = 0  # Low speed counter
    last_distance = float('inf')  # Last distance
    replan_threshold_distance = 30  # Replan distance threshold
    last_replan_step = -100  # Last replan step

    # Hide real mouse cursor
    pygame.mouse.set_visible(False)

    while running:
        # 1. Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False

        # 2. Model prediction and position update
        # Calculate distance and direction
        dist_to_target = math.sqrt((target_pos[0] - current_x)**2 + (target_pos[1] - current_y)**2)
        dir_x = (target_pos[0] - current_x) / (dist_to_target + 1e-6)
        dir_y = (target_pos[1] - current_y) / (dist_to_target + 1e-6)
        
        # Calculate progress
        initial_dist = math.sqrt((target_pos[0] - start_pos[0])**2 + (target_pos[1] - start_pos[1])**2)
        progress = 1.0 - (dist_to_target / (initial_dist + 1e-6))
        progress = max(0.0, min(1.0, progress))
        
        state = [
            current_x, current_y, current_vx, current_vy,
            start_pos[0], start_pos[1], target_pos[0], target_pos[1],
            dist_to_target, dir_x, dir_y, progress
        ]

        # Predict next velocity
        next_vx, next_vy = predict_next_velocity(model, scaler_X, scaler_Y, device, state, NOISE_SCALE, is_optimized)

        # Update position (P_new = P_current + V * delta_t)
        current_x += next_vx * DELTA_T
        current_y += next_vy * DELTA_T

        # Update speed
        current_vx = next_vx
        current_vy = next_vy
        step_count += 1

        trajectory.append((int(current_x), int(current_y)))

        # Boundary check
        current_x = max(0.0, min(float(SCREEN_WIDTH), current_x))
        current_y = max(0.0, min(float(SCREEN_HEIGHT), current_y))

        # Check if reached target
        dist = math.sqrt((current_x - target_pos[0])**2 + (current_y - target_pos[1])**2)
        velocity_mag = math.sqrt(current_vx**2 + current_vy**2)
        
        # ========== Fallback mechanism: intelligent replanning ==========
        should_replan = False
        replan_reason = ""
        
        # Condition 1: speed too low but far from target (stuck)
        if velocity_mag < 10 and dist > replan_threshold_distance * 1.5:
            low_speed_counter += 1
            if low_speed_counter >= 20:  # Continuous 8 steps low speed (about 0.064 seconds)
                should_replan = True
                replan_reason = "Low speed stagnation"
        else:
            low_speed_counter = 0
        
        # Condition 2: distance to target getting farther (deviating direction)
        if dist > last_distance + 50 and dist > replan_threshold_distance * 2:
            should_replan = True
            replan_reason = "Deviating from target"
        
        # Condition 3: approaching timeout but not yet at target (need to accelerate convergence)
        if step_count > POLLING_RATE * 3.5 and dist > TARGET_RADIUS * 3:
            should_replan = True
            replan_reason = "Approaching timeout"
        
        # Condition 4: hovering near target but unable to enter (fine-tuning failed)
        if step_count > POLLING_RATE * 2 and TARGET_RADIUS < dist < TARGET_RADIUS * 2.5 and velocity_mag < 20:
            should_replan = True
            replan_reason = "Hovering without entry"
        
        # Execute replanning
        if should_replan and step_count > 20:  # Allow replanning only after running at least 15 steps
            print(f"  → Replanning ({replan_reason}): distance={dist:.1f}px, speed={velocity_mag:.1f}, current position as new start")
            replan_points.append((int(current_x), int(current_y)))  # Record replan point
            start_pos = (current_x, current_y)
            current_vx = 0.0
            current_vy = 0.0
            step_count = 0
            low_speed_counter = 0
            last_distance = float('inf')
            replan_count += 1
            trajectory.append((int(current_x), int(current_y)))  # Retain connection point
            continue  # Skip this loop, start from new start
        
        last_distance = dist

        # Improved stop conditions:
        # 1. Stop immediately when very close to target center (5px)
        # 2. Within target range and low speed (<50)
        # 3. Timeout protection (extended to 8 seconds, because of replanning mechanism)
        if (dist <= 5 or (dist <= TARGET_RADIUS and velocity_mag < 50)) or step_count > POLLING_RATE * 8:
            # Judge hit: within target range and replan count no more than 2 times
            hit = dist <= TARGET_RADIUS and replan_count <= 2
            status = "✓ Hit" if hit else "✗ Miss"
            total_targets += 1
            if hit:
                hit_targets += 1
            total_error += dist
            avg_error = total_error / total_targets
            hit_rate = (hit_targets / total_targets) * 100
            print(f"{status} Target #{total_targets}. Steps: {step_count} (Time: {step_count*DELTA_T:.2f}s). Error: {dist:.1f}px. Hit rate: {hit_rate:.1f}% ({hit_targets}/{total_targets}). Average error: {avg_error:.1f}px. Replans: {replan_count}")
            
            # Simulate reaction time pause
            pygame.time.wait(random.randint(100, 400))

            # Set next movement
            start_pos = (current_x, current_y)
            current_vx = 0.0
            current_vy = 0.0
            trajectory = []
            step_count = 0
            low_speed_counter = 0
            last_distance = float('inf')
            replan_count = 0  # Reset replan count
            replan_points = []  # Clear replan points
            last_replan_step = -100  # Reset last replan step
            target_pos = generate_new_target(start_pos)


        # 3. Drawing
        screen.fill((0, 0, 0))

        # Draw target (green)
        pygame.draw.circle(screen, (0, 200, 0), target_pos, TARGET_RADIUS)
        # Draw start point (red)
        pygame.draw.circle(screen, (200, 0, 0), (int(start_pos[0]), int(start_pos[1])), 5)

        # Draw trajectory
        if len(trajectory) > 1:
            pygame.draw.lines(screen, (255, 255, 255), False, trajectory, 2)
        
        # Draw replan points (orange diamond markers)
        for replan_point in replan_points:
            pygame.draw.circle(screen, (255, 140, 0), replan_point, 6)
            pygame.draw.circle(screen, (255, 255, 0), replan_point, 3)

        # Draw simulated cursor (blue)
        pygame.draw.circle(screen, (0, 0, 255), (int(current_x), int(current_y)), 7)
        
        # ========== Draw statistics panel ==========
        # Semi-transparent background
        info_panel = pygame.Surface((320, 180))
        info_panel.set_alpha(230)
        info_panel.fill((30, 30, 30))
        screen.blit(info_panel, (10, 10))
        
        # Calculate real-time statistics
        current_hit_rate = (hit_targets / total_targets * 100) if total_targets > 0 else 0
        current_avg_error = (total_error / total_targets) if total_targets > 0 else 0
        current_time = step_count * DELTA_T
        
        # Title
        title_text = font.render("Statistics", True, (255, 255, 255))
        screen.blit(title_text, (20, 15))
        
        # Statistics
        y_offset = 50
        stats = [
            f"Hit Rate: {current_hit_rate:.1f}% ({hit_targets}/{total_targets})",
            f"Average Error: {current_avg_error:.1f} px",
            f"Current Target: #{total_targets + 1}",
            f"Current Distance: {dist:.1f} px",
            f"Current Speed: {velocity_mag:.1f} px/s",
            f"Current Time: {current_time:.2f} s",
            f"Replan Count: {replan_count}"
        ]
        
        # Set color based on hit rate
        if current_hit_rate >= 90:
            rate_color = (0, 255, 0)  # Green
        elif current_hit_rate >= 70:
            rate_color = (255, 255, 0)  # Yellow
        else:
            rate_color = (255, 100, 100)  # Red
        
        for i, stat in enumerate(stats):
            if i == 0:  # Hit rate uses special color
                text = small_font.render(stat, True, rate_color)
            else:
                text = small_font.render(stat, True, (200, 200, 200))
            screen.blit(text, (20, y_offset + i * 20))

        pygame.display.flip()

        # 4. Control frame rate
        clock.tick(POLLING_RATE)

    pygame.mouse.set_visible(True)
    pygame.quit()

def generate_new_target(start_pos):
    while True:
        target_pos = (random.randint(TARGET_RADIUS, SCREEN_WIDTH - TARGET_RADIUS),
                      random.randint(TARGET_RADIUS, SCREEN_HEIGHT - TARGET_RADIUS))
        dist = math.sqrt((target_pos[0] - start_pos[0])**2 + (target_pos[1] - start_pos[1])**2)
        if dist > 150:
            return target_pos

if __name__ == '__main__':
    model, scaler_X, scaler_Y, device, is_optimized = load_model_and_scalers()
    if model is not None:
        if is_optimized:
            print("\n" + "="*60)
            print("Using OPTIMIZED model (expect lower CPU usage & latency)")
            print("="*60 + "\n")
        else:
            print("\n" + "="*60)
            print("Using ORIGINAL model")
            print("Tip: Run optimize_model.py to create optimized model")
            print("="*60 + "\n")
        run_visualization(model, scaler_X, scaler_Y, device, is_optimized)
    else:
        print("Failed to load model. Exiting.")
