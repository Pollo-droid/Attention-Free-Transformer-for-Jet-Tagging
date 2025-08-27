#!/usr/bin/env python
"""
Test trained AFT model with the same metrics as AFT training/evaluation.
This script loads a trained AFT model and runs comprehensive testing.
"""
import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_curve, auc, roc_auc_score
import time

# Add project root to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.TransformerAFT import build_aft_transformer_classifier

def load_test_data(data_dir, num_particles=150):
    """Load test data for evaluation"""
    print(f"📊 Loading test data from {data_dir}")
    
    # Load test data
    x_test = np.load(os.path.join(data_dir, f"x_val_robust_{num_particles}const_ptetaphi.npy"))
    y_test = np.load(os.path.join(data_dir, f"y_val_robust_{num_particles}const_ptetaphi.npy"))
    
    print(f"✅ Loaded test data: x={x_test.shape}, y={y_test.shape}")
    return x_test, y_test

def apply_kt_sorting(x):
    """Apply kt sorting to the data"""
    print("🔄 Applying kt sorting...")
    
    # kt sorting: pt * sqrt(eta^2 + phi^2)
    key = x[:, :, 0] * np.sqrt(x[:, :, 1]**2 + x[:, :, 2]**2)
    idx = np.argsort(key, axis=1)[:, ::-1]  # Sort in descending order
    x_sorted = np.take_along_axis(x, idx[:, :, None], axis=1)
    
    print("✅ kt sorting applied")
    return x_sorted

def get_flops(model, input_shape):
    """Compute FLOPs for the model"""
    print("🧮 Computing FLOPs...")
    
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2_as_graph,
    )

    spec_x = tf.TensorSpec(input_shape, tf.float32)

    @tf.function
    def model_fn(x):
        return model(x)

    concrete = model_fn.get_concrete_function(spec_x)
    frozen, graph_def = convert_variables_to_constants_v2_as_graph(concrete)
    
    with tf.Graph().as_default() as g:
        tf.compat.v1.import_graph_def(graph_def, name="")
        run_meta = tf.compat.v1.RunMetadata()
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        prof = tf.compat.v1.profiler.profile(
            graph=g, run_meta=run_meta, cmd="op", options=opts
        )
        flops = prof.total_float_ops
    
    print(f"✅ FLOPs computed: {flops:,}")
    return flops

def profile_gpu_memory(model, input_data):
    """Profile GPU memory usage during inference"""
    print("💾 Profiling GPU memory...")
    
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")

        @tf.function
        def infer(x):
            return model(x, training=False)

        # Warm-up
        _ = infer(input_data[:1])
        
        # Profile
        _ = infer(input_data)

        mem = tf.config.experimental.get_memory_info("GPU:0")
        current_mb = mem["current"] / (1024**2)
        peak_mb = mem["peak"] / (1024**2)
        
        print(f"✅ GPU memory - Current: {current_mb:.1f} MB, Peak: {peak_mb:.1f} MB")
        return current_mb, peak_mb
    except Exception as e:
        print(f"⚠️ GPU memory profiling failed: {e}")
        return None, None

def measure_inference_time(model, input_data, batch_size=64):
    """Measure inference time"""
    print("⏱️ Measuring inference time...")
    
    # Warm-up
    _ = model.predict(input_data[:batch_size], batch_size=batch_size, verbose=0)
    
    # Measure time
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = model.predict(input_data[:batch_size], batch_size=batch_size, verbose=0)
        times.append(time.perf_counter() - t0)
    
    avg_time = np.mean(times)
    avg_time_per_event = avg_time / batch_size
    avg_time_ns = avg_time_per_event * 1e9
    
    print(f"✅ Inference time - Avg: {avg_time_per_event:.6f}s ({avg_time_ns:.2f} ns per event)")
    return avg_time_per_event, avg_time_ns

def compute_metrics(model, x_test, y_test, batch_size=64):
    """Compute accuracy and ROC metrics"""
    print("📊 Computing metrics...")
    
    # Get predictions
    predictions = model.predict(x_test, batch_size=batch_size, verbose=0)
    
    # Accuracy
    y_pred_classes = np.argmax(predictions, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    
    # ROC AUC
    roc_auc = roc_auc_score(y_test, predictions, average="macro", multi_class="ovo")
    
    print(f"✅ Accuracy: {accuracy:.4f}")
    print(f"✅ ROC AUC: {roc_auc:.4f}")
    
    return accuracy, roc_auc, predictions

def plot_roc_curves(y_test, predictions, save_path):
    """Plot ROC curves for all classes"""
    print("📈 Plotting ROC curves...")
    
    labels = ["q", "g", "W", "Z", "t"]
    
    plt.figure(figsize=(10, 8))
    
    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_test[:, i], predictions[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - AFT Local (No Interaction) Model')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ ROC curves saved to {save_path}")

def compute_background_rejection(y_test, predictions):
    """Compute background rejection at 80% signal efficiency"""
    print("🎯 Computing background rejection...")
    
    labels = ["q", "g", "W", "Z", "t"]
    rej_vals = []
    
    for i, label in enumerate(labels[1:], start=1):  # Skip first class (q)
        # Create binary classification: signal vs background
        mask_bg = np.ones_like(y_test[:, 0], dtype=bool)
        bin_y = (y_test[:, i] == 1).astype(int)
        bin_s = predictions[:, i]
        
        # Compute ROC for this class
        fpr, tpr, _ = roc_curve(bin_y, bin_s)
        
        # Find background rejection at 80% signal efficiency
        idx = np.argmin(np.abs(tpr - 0.8))
        if idx < len(fpr) and fpr[idx] > 0:
            rej = 1.0 / fpr[idx]
            rej_vals.append(rej)
            print(f"   {label}: Background rejection @80% = {rej:.3f}")
        else:
            print(f"   {label}: Could not compute rejection @80%")
    
    if rej_vals:
        avg_rej = np.mean(rej_vals)
        print(f"✅ Average background rejection @80%: {avg_rej:.3f}")
        return avg_rej
    else:
        print("⚠️ Could not compute average background rejection")
        return None

def main():
    print("🧪 AFT Local (No Interaction) Model Testing")
    print("=" * 60)
    
    # Configuration
    model_path = "/part-vol-3/SAL-T4HEP/runs/aft-local-no-interaction-hls4ml-20250823_202849/150/kt/simple/trial-0"
    data_dir = "/j-jepa-vol/l1-jet-id/data/jetid/processed"
    num_particles = 150
    feature_dim = 3
    output_dim = 5
    
    print(f"📁 Model path: {model_path}")
    print(f"📊 Data directory: {data_dir}")
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model path not found: {model_path}")
        return
    
    # Load test data
    try:
        x_test, y_test = load_test_data(data_dir, num_particles)
    except Exception as e:
        print(f"❌ Failed to load test data: {e}")
        return
    
    # Apply kt sorting
    x_test = apply_kt_sorting(x_test)
    
    # Build model architecture
    print("🏗️ Building model architecture...")
    model = build_aft_transformer_classifier(
        num_particles=num_particles,
        feature_dim=feature_dim,
        d_model=16,
        d_ff=16,
        output_dim=output_dim,
        max_seqlen=150,
        num_layers=1,
        aft_type="simple",  # No interaction matrix
    )
    
    # Load trained weights
    weights_path = os.path.join(model_path, "best.weights.h5")
    if os.path.exists(weights_path):
        print(f"📥 Loading weights from: {weights_path}")
        model.load_weights(weights_path)
    else:
        print(f"⚠️ Best weights not found, trying model.weights.h5")
        weights_path = os.path.join(model_path, "model.weights.h5")
        if os.path.exists(weights_path):
            model.load_weights(weights_path)
        else:
            print(f"❌ No weights found in {model_path}")
            return
    
    print(f"✅ Model loaded successfully")
    print(f"📊 Model parameters: {model.count_params():,}")
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Run comprehensive testing
    print("\n" + "="*60)
    print("🧪 RUNNING COMPREHENSIVE TESTS")
    print("="*60)
    
    # 1. FLOPs computation
    flops = get_flops(model, (1, num_particles, feature_dim))
    macs = flops // 2
    
    # 2. GPU memory profiling
    current_mb, peak_mb = profile_gpu_memory(model, x_test[:64])
    
    # 3. Inference time measurement
    avg_time, avg_time_ns = measure_inference_time(model, x_test, batch_size=64)
    
    # 4. Accuracy and ROC metrics
    accuracy, roc_auc, predictions = compute_metrics(model, x_test, y_test, batch_size=64)
    
    # 5. Plot ROC curves
    roc_plot_path = os.path.join(model_path, "test_roc_curves.png")
    plot_roc_curves(y_test, predictions, roc_plot_path)
    
    # 6. Background rejection
    avg_rejection = compute_background_rejection(y_test, predictions)
    
    # Print comprehensive results
    print("\n" + "="*60)
    print("📊 COMPREHENSIVE TEST RESULTS")
    print("="*60)
    print(f"🔢 Model Parameters: {model.count_params():,}")
    print(f"🧮 FLOPs per inference: {flops:,}")
    print(f"🧮 MACs per inference: {macs:,}")
    print(f"💾 GPU Memory - Current: {current_mb:.1f} MB, Peak: {peak_mb:.1f} MB")
    print(f"⏱️ Inference Time: {avg_time_ns:.2f} ns per event")
    print(f"📊 Test Accuracy: {accuracy:.4f}")
    print(f"📊 ROC AUC: {roc_auc:.4f}")
    if avg_rejection:
        print(f"🎯 Avg Background Rejection @80%: {avg_rejection:.3f}")
    
    # Save results to file
    results_file = os.path.join(model_path, "test_results.txt")
    with open(results_file, 'w') as f:
        f.write("AFT Local (No Interaction) Model Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model Parameters: {model.count_params():,}\n")
        f.write(f"FLOPs per inference: {flops:,}\n")
        f.write(f"MACs per inference: {macs:,}\n")
        f.write(f"GPU Memory - Current: {current_mb:.1f} MB, Peak: {peak_mb:.1f} MB\n")
        f.write(f"Inference Time: {avg_time_ns:.2f} ns per event\n")
        f.write(f"Test Accuracy: {accuracy:.4f}\n")
        f.write(f"ROC AUC: {roc_auc:.4f}\n")
        if avg_rejection:
            f.write(f"Avg Background Rejection @80%: {avg_rejection:.3f}\n")
    
    print(f"\n💾 Results saved to: {results_file}")
    print(f"📈 ROC curves saved to: {roc_plot_path}")
    
    print("\n🎉 Testing completed successfully!")

if __name__ == "__main__":
    main()
