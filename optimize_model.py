import torch
import torch.nn as nn
import pickle
import os
import sys
from train_model import MouseMovementMLP, INPUT_DIM, OUTPUT_DIM, NOISE_DIM

# Check command line arguments
USE_STUDENT = '--student' in sys.argv

# Paths
if USE_STUDENT:
    MODEL_PATH = 'mouse_mlp_student.pth'
    OPTIMIZED_MODEL_SAVE_PATH = 'mouse_mlp_student_optimized.pt'
    print("\n*** Optimizing STUDENT model ***\n")
else:
    MODEL_PATH = 'mouse_mlp_model.pth'
    OPTIMIZED_MODEL_SAVE_PATH = 'mouse_mlp_optimized_fused_qdyn_jit.pt'
    print("\n*** Optimizing TEACHER model ***\n")

SCALER_PATH = 'mouse_scaler.pkl'

def fuse_batchnorm(model: nn.Module):
    """Fuse BatchNorm layers into preceding Linear layers"""
    print("\nStarting BatchNorm Fusion...")
    model.eval()
    
    try:
        if hasattr(model, 'layer1') and hasattr(model, 'batch_norm1'):
            linear = model.layer1
            bn = model.batch_norm1
            
            bn_weight = bn.weight.data
            bn_bias = bn.bias.data
            bn_mean = bn.running_mean
            bn_var = bn.running_var
            bn_eps = bn.eps
            
            scale = bn_weight / torch.sqrt(bn_var + bn_eps)
            linear.weight.data = linear.weight.data * scale.unsqueeze(1)
            linear.bias.data = (linear.bias.data - bn_mean) * scale + bn_bias
            
            print("  ✓ Fused layer1 + batch_norm1")
        # Layer 2: layer2 + batch_norm2
        if hasattr(model, 'layer2') and hasattr(model, 'batch_norm2'):
            linear = model.layer2
            bn = model.batch_norm2
            
            bn_weight = bn.weight.data
            bn_bias = bn.bias.data
            bn_mean = bn.running_mean
            bn_var = bn.running_var
            bn_eps = bn.eps
            
            scale = bn_weight / torch.sqrt(bn_var + bn_eps)
            linear.weight.data = linear.weight.data * scale.unsqueeze(1)
            linear.bias.data = (linear.bias.data - bn_mean) * scale + bn_bias
            
            print("  ✓ Fused layer2 + batch_norm2")
        # Layer 3: layer3 + batch_norm3
        if hasattr(model, 'layer3') and hasattr(model, 'batch_norm3'):
            linear = model.layer3
            bn = model.batch_norm3
            
            bn_weight = bn.weight.data
            bn_bias = bn.bias.data
            bn_mean = bn.running_mean
            bn_var = bn.running_var
            bn_eps = bn.eps
            
            scale = bn_weight / torch.sqrt(bn_var + bn_eps)
            linear.weight.data = linear.weight.data * scale.unsqueeze(1)
            linear.bias.data = (linear.bias.data - bn_mean) * scale + bn_bias
            
            print("  ✓ Fused layer3 + batch_norm3")
        
        print("BatchNorm layers fused successfully.")
        return model
    except Exception as e:
        print(f"Warning: Failed to fuse BatchNorm layers: {e}.")
        print("Continuing without BatchNorm fusion...")
        return model


def fuse_normalization(model: nn.Module, scaler_X, scaler_Y):
    """Fuse input/output normalization into first/last layers"""
    print("\nStarting Normalization Fusion (Weight Folding)...")
    model.eval()
    
    # Get parameter tensors
    X_mean = torch.tensor(scaler_X.mean_, dtype=torch.float32)
    X_scale = torch.tensor(scaler_X.scale_, dtype=torch.float32)
    Y_mean = torch.tensor(scaler_Y.mean_, dtype=torch.float32)
    Y_scale = torch.tensor(scaler_Y.scale_, dtype=torch.float32)

    W1 = model.layer1.weight.data
    B1 = model.layer1.bias.data
    
    W1_X = W1[:, :INPUT_DIM]
    W1_Z = W1[:, INPUT_DIM:]
    
    W1_X_fused = W1_X / X_scale
    B1_fused = B1 - (W1_X_fused @ X_mean)
    
    W1_fused = torch.cat((W1_X_fused, W1_Z), dim=1)
    model.layer1.weight.data = W1_fused
    model.layer1.bias.data = B1_fused

    # --- 2. Fuse output denormalization into Output Layer ---
    W_out = model.output_layer.weight.data
    B_out = model.output_layer.bias.data
    
    Y_scale_expanded = Y_scale.unsqueeze(-1)
    W_out_fused = W_out * Y_scale_expanded
    B_out_fused = B_out * Y_scale + Y_mean
    
    model.output_layer.weight.data = W_out_fused
    model.output_layer.bias.data = B_out_fused
    print("Normalization fused successfully.")
    
    return model


def apply_dynamic_quantization(model):
    """Apply dynamic quantization to Linear layers"""
    print("\nApplying Dynamic Quantization (INT8)...")
    model.to('cpu')
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},  # Only quantize Linear layers
        dtype=torch.qint8
    )
    print("Dynamic quantization applied.")
    return quantized_model


def compile_with_jit(model):
    """Compile model using TorchScript"""
    print("\nCompiling model using TorchScript (JIT)...")
    try:
        scripted_model = torch.jit.script(model)
        print("JIT compilation successful.")
        return frozen_model
    except Exception as e:
        print(f"Error during TorchScript compilation: {e}.")
        print("Returning model without JIT compilation.")
        return model


def optimize_model():
    """Run model optimization pipeline"""
    print("="*60)
    print("Model Optimization Pipeline")
    print("="*60)
    
    # Check if necessary files exist
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file {MODEL_PATH} not found.")
        print("Please run train_model.py first.")
        return
    
    if not os.path.exists(SCALER_PATH):
        print(f"Error: Scaler file {SCALER_PATH} not found.")
        print("Please run train_model.py first.")
        return
    
    # Load original model
    print(f"\nLoading original model from {MODEL_PATH}...")
    
    # Load according to model type
    if USE_STUDENT:
        # Import student model class
        try:
            from distill_model import StudentMouseMovementMLP, STUDENT_HIDDEN_DIMS
            model = StudentMouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM, STUDENT_HIDDEN_DIMS)
            print("Loading student model...")
        except ImportError:
            print("Error: Cannot import StudentMouseMovementMLP from distill_model.py")
            return
    else:
        model = MouseMovementMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
        print("Loading teacher model...")
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    print("Original model loaded successfully.")
    
    # Load Scalers
    print(f"\nLoading scalers from {SCALER_PATH}...")
    with open(SCALER_PATH, 'rb') as f:
        scalers = pickle.load(f)
    scaler_X = scalers['scaler_X']
    scaler_Y = scalers['scaler_Y']
    print("Scalers loaded successfully.")
    
    # --- Optimization pipeline starts ---
    print("\n" + "="*60)
    print("Starting Post-Training Optimization Pipeline...")
    print("="*60)
    
    optimized_model = fuse_batchnorm(model)
    optimized_model = fuse_normalization(optimized_model, scaler_X, scaler_Y)
    
    print("\nCreating simplified model for JIT compilation...")
    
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
            
            x2 = self.activation(self.layer2(x1))
            
            x3 = self.layer3(x2)
            x3 = x3 + x1
            x3 = self.activation(x3)
            
            x = self.output_layer(x3)
            return x
    
    # Student model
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
            noise_scale = (1.0 - progress) ** 2
            z = z * noise_scale.unsqueeze(-1)
            
            x_input = torch.cat((x, z), dim=-1)
            
            x1 = self.activation(self.layer1(x_input))
            
            x2 = self.layer2(x1)
            if self.hidden_dims[1] == self.hidden_dims[0]:
                x2 = x2 + x1
            x2 = self.activation(x2)
            
            x3 = self.activation(self.layer3(x2))
            
            x = self.output_layer(x3)
            return x
    
    # Copy fused weights to simplified model
    if USE_STUDENT:
        simplified_model = OptimizedStudentMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM, STUDENT_HIDDEN_DIMS)
    else:
        simplified_model = OptimizedTeacherMLP(INPUT_DIM, OUTPUT_DIM, NOISE_DIM)
    
    simplified_model.layer1.weight.data = optimized_model.layer1.weight.data.clone()
    simplified_model.layer1.bias.data = optimized_model.layer1.bias.data.clone()
    simplified_model.layer2.weight.data = optimized_model.layer2.weight.data.clone()
    simplified_model.layer2.bias.data = optimized_model.layer2.bias.data.clone()
    simplified_model.layer3.weight.data = optimized_model.layer3.weight.data.clone()
    simplified_model.layer3.bias.data = optimized_model.layer3.bias.data.clone()
    simplified_model.output_layer.weight.data = optimized_model.output_layer.weight.data.clone()
    simplified_model.output_layer.bias.data = optimized_model.output_layer.bias.data.clone()
    simplified_model.eval()
    
    print("\nAttempting JIT compilation on simplified model...")
    jit_model = compile_with_jit(simplified_model)
    jit_success = (jit_model is not simplified_model)
    
    if jit_success:
        try:
            torch.jit.save(jit_model, OPTIMIZED_MODEL_SAVE_PATH)
            print(f"\n{'='*60}")
            print(f"Success! Optimized model saved to:")
            print(f"  {OPTIMIZED_MODEL_SAVE_PATH}")
            
            original_size = os.path.getsize(MODEL_PATH) / (1024*1024)
            optimized_size = os.path.getsize(OPTIMIZED_MODEL_SAVE_PATH) / (1024*1024)
            print(f"\nModel size comparison:")
            print(f"  Original: {original_size:.4f} MB")
            print(f"  Optimized (JIT): {optimized_size:.4f} MB")
            print(f"{'='*60}")
            print("\nOptimizations applied:")
            print("  ✓ BatchNorm Fusion")
            print("  ✓ Normalization Fusion (Weight Folding)")
            print("  ✓ TorchScript JIT Compilation")
            print("  ✓ Removed Dropout (inference mode)")
            print("\nYou can now use the optimized model in visualize_prediction.py")
            jit_success = True
        except Exception as e:
            print(f"\nFailed to save JIT model: {e}")
            jit_success = False
    
    if not jit_success:
        print("\nJIT compilation failed or save failed. Saving fused model without JIT...")
        torch.save(simplified_model.state_dict(), OPTIMIZED_MODEL_SAVE_PATH.replace('.pt', '_fused.pth'))
        print(f"\nFused model saved to: {OPTIMIZED_MODEL_SAVE_PATH.replace('.pt', '_fused.pth')}")
        print("\nOptimizations applied:")
        print("  ✓ BatchNorm Fusion")
        print("  ✓ Normalization Fusion (Weight Folding)")
        print("  ✓ Removed Dropout (inference mode)")
        print("  ✗ TorchScript JIT Compilation (failed)")
        print("\nNote: The fused model still provides significant performance benefits.")


if __name__ == '__main__':
    optimize_model()