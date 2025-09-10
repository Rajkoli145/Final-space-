
import torch
import numpy as np
import time
from typing import Dict, Any, Tuple
import psutil
import threading

class PerformanceOptimizer:
    """Advanced performance optimization for spacecraft AI."""

    def __init__(self):
        self.optimization_history = []
        self.performance_metrics = {}

    def optimize_inference_speed(self, model) -> Tuple[Any, Dict]:
        """Optimize model for faster inference."""
        optimizations_applied = {}

        # Model compilation
        try:
            compiled_model = torch.compile(model.policy)
            optimizations_applied["torch_compile"] = True
        except:
            compiled_model = model
            optimizations_applied["torch_compile"] = False

        # Mixed precision
        try:
            model.policy = model.policy.half()
            optimizations_applied["half_precision"] = True
        except:
            optimizations_applied["half_precision"] = False

        # CPU optimization
        if not torch.cuda.is_available():
            torch.set_num_threads(min(8, psutil.cpu_count()))
            optimizations_applied["cpu_threads"] = torch.get_num_threads()

        return compiled_model, optimizations_applied

    def optimize_memory_usage(self, model) -> Dict:
        """Optimize memory usage."""
        initial_memory = self._get_memory_usage()

        # Gradient checkpointing
        try:
            if hasattr(model.policy, 'enable_gradient_checkpointing'):
                model.policy.enable_gradient_checkpointing()
                gradient_checkpointing = True
            else:
                gradient_checkpointing = False
        except:
            gradient_checkpointing = False

        # Memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        final_memory = self._get_memory_usage()
        memory_saved = initial_memory - final_memory

        return {
            "gradient_checkpointing": gradient_checkpointing,
            "memory_saved_mb": memory_saved,
            "final_memory_mb": final_memory
        }

    def benchmark_performance(self, model, n_iterations: int = 1000) -> Dict:
        """Comprehensive performance benchmarking."""

        # Inference speed benchmark
        inference_times = []
        dummy_input = torch.randn(1, model.policy.observation_space.shape[0])

        for _ in range(n_iterations):
            start_time = time.perf_counter()
            with torch.no_grad():
                _ = model.policy(dummy_input)
            end_time = time.perf_counter()
            inference_times.append((end_time - start_time) * 1000)  # Convert to ms

        # Memory usage
        memory_usage = self._get_memory_usage()

        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)

        results = {
            "avg_inference_time_ms": np.mean(inference_times),
            "min_inference_time_ms": np.min(inference_times),
            "max_inference_time_ms": np.max(inference_times),
            "std_inference_time_ms": np.std(inference_times),
            "memory_usage_mb": memory_usage,
            "cpu_usage_percent": cpu_percent,
            "inferences_per_second": 1000 / np.mean(inference_times)
        }

        return results

    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024  # Convert to MB

    def monitor_performance_realtime(self, model, duration_seconds: int = 60):
        """Monitor performance in real-time."""
        monitoring_data = []
        start_time = time.time()

        def monitor():
            while time.time() - start_time < duration_seconds:
                timestamp = time.time()
                memory = self._get_memory_usage()
                cpu = psutil.cpu_percent()

                monitoring_data.append({
                    "timestamp": timestamp,
                    "memory_mb": memory,
                    "cpu_percent": cpu
                })

                time.sleep(1)

        monitor_thread = threading.Thread(target=monitor)
        monitor_thread.start()

        # Run inference during monitoring
        dummy_input = torch.randn(1, model.policy.observation_space.shape[0])
        inference_count = 0

        while time.time() - start_time < duration_seconds:
            with torch.no_grad():
                _ = model.policy(dummy_input)
            inference_count += 1

        monitor_thread.join()

        return {
            "monitoring_data": monitoring_data,
            "total_inferences": inference_count,
            "avg_inferences_per_second": inference_count / duration_seconds
        }
