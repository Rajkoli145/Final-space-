"""
Comprehensive Monitoring Infrastructure for NEW PHASE 2 Training System

This module provides real-time monitoring, metrics tracking, and visualization
for the Phase 2 integrated training system including:
1. Training progress monitoring
2. Architecture performance tracking
3. System resource monitoring
4. Safety metrics monitoring
5. Real-time visualization dashboard

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 2 - Cutting-Edge AI Architecture
"""

import torch
import numpy as np
import time
import logging
import json
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, asdict, field
from collections import defaultdict, deque
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
import pandas as pd

# Monitoring configuration
@dataclass
class MonitoringConfig:
    """Configuration for Phase 2 monitoring system"""

    # Monitoring intervals
    metrics_update_interval: float = 1.0  # seconds
    visualization_update_interval: float = 5.0  # seconds
    system_monitor_interval: float = 2.0  # seconds

    # Storage configuration
    save_dir: Path = Path("monitoring_logs")
    max_history_length: int = 10000
    save_interval: int = 100  # Save every N updates

    # Visualization settings
    plot_window_size: int = 1000  # Number of points to show in plots
    figure_size: Tuple[int, int] = (15, 10)

    # Alert thresholds
    cpu_threshold: float = 90.0  # %
    memory_threshold: float = 90.0  # %
    gpu_memory_threshold: float = 90.0  # %
    training_loss_spike_threshold: float = 2.0  # std deviations

    # Monitoring features
    enable_system_monitoring: bool = True
    enable_visualization: bool = True
    enable_alerts: bool = True
    enable_safety_monitoring: bool = True

    def __post_init__(self):
        self.save_dir.mkdir(exist_ok=True, parents=True)


class MetricsCollector:
    """Collects and manages training metrics"""

    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.metrics_history = defaultdict(lambda: deque(maxlen=config.max_history_length))
        self.timestamps = deque(maxlen=config.max_history_length)
        self.lock = threading.Lock()

        # Initialize metric categories
        self.training_metrics = [
            'total_loss', 'transformer_loss', 'diffusion_loss', 'fleet_loss',
            'policy_loss', 'value_loss', 'learning_rate'
        ]

        self.evaluation_metrics = [
            'success_rate', 'safety_score', 'mean_reward', 'episode_length',
            'collision_rate', 'fuel_efficiency'
        ]

        self.system_metrics = [
            'cpu_usage', 'memory_usage', 'gpu_usage', 'gpu_memory',
            'training_throughput', 'inference_time'
        ]

        self.architecture_metrics = [
            'transformer_accuracy', 'diffusion_planning_error', 'fleet_coordination_score',
            'attention_entropy', 'trajectory_diversity', 'communication_efficiency'
        ]

    def update_metrics(self, metrics: Dict[str, float], timestamp: Optional[float] = None):
        """Update metrics with thread safety"""
        if timestamp is None:
            timestamp = time.time()

        with self.lock:
            self.timestamps.append(timestamp)

            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    self.metrics_history[metric_name].append(float(value))

    def get_recent_metrics(self, metric_names: List[str], window_size: int = 100) -> Dict[str, List[float]]:
        """Get recent metrics for specified names"""
        with self.lock:
            recent_metrics = {}
            for name in metric_names:
                if name in self.metrics_history:
                    recent_data = list(self.metrics_history[name])[-window_size:]
                    recent_metrics[name] = recent_data
                else:
                    recent_metrics[name] = []
            return recent_metrics

    def get_metric_statistics(self, metric_name: str, window_size: int = 1000) -> Dict[str, float]:
        """Get statistics for a specific metric"""
        with self.lock:
            if metric_name not in self.metrics_history:
                return {}

            recent_data = list(self.metrics_history[metric_name])[-window_size:]
            if not recent_data:
                return {}

            return {
                'mean': np.mean(recent_data),
                'std': np.std(recent_data),
                'min': np.min(recent_data),
                'max': np.max(recent_data),
                'median': np.median(recent_data),
                'latest': recent_data[-1] if recent_data else 0.0
            }


class SystemMonitor:
    """Monitors system resources and performance"""

    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.monitoring = False
        self.monitor_thread = None
        self.metrics_collector = None

    def start_monitoring(self, metrics_collector: MetricsCollector):
        """Start system monitoring in separate thread"""
        self.metrics_collector = metrics_collector
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop_monitoring(self):
        """Stop system monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5.0)

    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.monitoring:
            try:
                system_metrics = self._collect_system_metrics()
                self.metrics_collector.update_metrics(system_metrics)
                time.sleep(self.config.system_monitor_interval)
            except Exception as e:
                logging.warning(f"System monitoring error: {e}")
                time.sleep(self.config.system_monitor_interval)

    def _collect_system_metrics(self) -> Dict[str, float]:
        """Collect current system metrics"""
        metrics = {}

        # CPU and Memory
        metrics['cpu_usage'] = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        metrics['memory_usage'] = memory.percent
        metrics['memory_available_gb'] = memory.available / (1024**3)

        # GPU metrics (if available)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                device = f"cuda:{i}"

                # GPU memory
                memory_allocated = torch.cuda.memory_allocated(i) / (1024**3)
                memory_reserved = torch.cuda.memory_reserved(i) / (1024**3)
                memory_total = torch.cuda.get_device_properties(i).total_memory / (1024**3)

                metrics[f'gpu_{i}_memory_allocated_gb'] = memory_allocated
                metrics[f'gpu_{i}_memory_reserved_gb'] = memory_reserved
                metrics[f'gpu_{i}_memory_usage_percent'] = (memory_reserved / memory_total) * 100

                # GPU utilization (approximated)
                try:
                    gpu_util = torch.cuda.utilization(i)
                    metrics[f'gpu_{i}_utilization_percent'] = gpu_util
                except:
                    pass  # Not available on all systems

        # Disk usage
        disk = psutil.disk_usage('/')
        metrics['disk_usage_percent'] = (disk.used / disk.total) * 100
        metrics['disk_available_gb'] = disk.free / (1024**3)

        # Network I/O
        network = psutil.net_io_counters()
        metrics['network_bytes_sent'] = network.bytes_sent
        metrics['network_bytes_recv'] = network.bytes_recv

        return metrics


class SafetyMonitor:
    """Monitors safety-critical metrics and constraints"""

    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.safety_violations = deque(maxlen=1000)
        self.alert_history = deque(maxlen=500)

        # Safety thresholds
        self.safety_thresholds = {
            'collision_rate': 0.1,  # Maximum 10% collision rate
            'constraint_violation_rate': 0.05,  # Maximum 5% constraint violations
            'fuel_depletion_rate': 0.02,  # Maximum 2% fuel depletion failures
            'system_failure_rate': 0.01,  # Maximum 1% system failures
            'response_time': 0.1,  # Maximum 100ms response time
        }

    def check_safety_constraints(self, metrics: Dict[str, float]) -> List[str]:
        """Check safety constraints and return violations"""
        violations = []
        timestamp = time.time()

        for metric_name, threshold in self.safety_thresholds.items():
            if metric_name in metrics:
                value = metrics[metric_name]
                if value > threshold:
                    violation = {
                        'timestamp': timestamp,
                        'metric': metric_name,
                        'value': value,
                        'threshold': threshold,
                        'severity': self._get_violation_severity(metric_name, value, threshold)
                    }
                    violations.append(violation)
                    self.safety_violations.append(violation)

        return violations

    def _get_violation_severity(self, metric_name: str, value: float, threshold: float) -> str:
        """Determine violation severity"""
        ratio = value / threshold

        if ratio >= 2.0:
            return "CRITICAL"
        elif ratio >= 1.5:
            return "HIGH"
        elif ratio >= 1.2:
            return "MEDIUM"
        else:
            return "LOW"

    def generate_safety_report(self) -> Dict[str, Any]:
        """Generate comprehensive safety report"""
        if not self.safety_violations:
            return {"status": "SAFE", "violations": 0, "report": "No safety violations detected"}

        recent_violations = [v for v in self.safety_violations
                           if v['timestamp'] > time.time() - 3600]  # Last hour

        violation_counts = defaultdict(int)
        severity_counts = defaultdict(int)

        for violation in recent_violations:
            violation_counts[violation['metric']] += 1
            severity_counts[violation['severity']] += 1

        return {
            "status": "VIOLATIONS_DETECTED" if recent_violations else "SAFE",
            "total_violations": len(self.safety_violations),
            "recent_violations": len(recent_violations),
            "violation_breakdown": dict(violation_counts),
            "severity_breakdown": dict(severity_counts),
            "most_frequent_violation": max(violation_counts, key=violation_counts.get) if violation_counts else None
        }


class AlertSystem:
    """Handles alerts and notifications for monitoring system"""

    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.alert_handlers = []
        self.alert_cooldowns = defaultdict(float)  # Prevent spam
        self.cooldown_duration = 300  # 5 minutes

    def add_alert_handler(self, handler: Callable[[str, str, Dict], None]):
        """Add custom alert handler"""
        self.alert_handlers.append(handler)

    def trigger_alert(self, alert_type: str, message: str, context: Dict[str, Any]):
        """Trigger an alert if not in cooldown"""
        current_time = time.time()
        alert_key = f"{alert_type}_{hash(message) % 10000}"

        # Check cooldown
        if current_time - self.alert_cooldowns.get(alert_key, 0) < self.cooldown_duration:
            return  # Still in cooldown

        # Update cooldown
        self.alert_cooldowns[alert_key] = current_time

        # Send alert to all handlers
        for handler in self.alert_handlers:
            try:
                handler(alert_type, message, context)
            except Exception as e:
                logging.error(f"Alert handler failed: {e}")

        # Default console logging
        timestamp = datetime.fromtimestamp(current_time).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n🚨 ALERT [{alert_type}] at {timestamp}")
        print(f"   Message: {message}")
        if context:
            print(f"   Context: {json.dumps(context, indent=2)}")

    def default_console_handler(self, alert_type: str, message: str, context: Dict):
        """Default console alert handler"""
        logging.warning(f"ALERT [{alert_type}]: {message}")


class Phase2Monitor:
    """Main monitoring system for Phase 2 training"""

    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.metrics_collector = MetricsCollector(config)
        self.system_monitor = SystemMonitor(config)
        self.safety_monitor = SafetyMonitor(config)
        self.alert_system = AlertSystem(config)

        # Training state
        self.training_start_time = None
        self.last_save_time = time.time()
        self.update_counter = 0

        # Visualization
        self.visualization_active = False
        self.fig = None
        self.axes = None
        self.animation = None

        # Setup default alert handlers
        self.alert_system.add_alert_handler(self.alert_system.default_console_handler)

    def start_monitoring(self):
        """Start all monitoring components"""
        self.training_start_time = time.time()
        self.logger.info("🔍 Starting NEW PHASE 2 Monitoring System...")

        # Start system monitoring
        if self.config.enable_system_monitoring:
            self.system_monitor.start_monitoring(self.metrics_collector)

        # Start visualization if enabled
        if self.config.enable_visualization:
            self.start_visualization()

        self.logger.info("✅ Monitoring system started successfully")

    def stop_monitoring(self):
        """Stop all monitoring components"""
        self.logger.info("⏹️ Stopping monitoring system...")

        # Stop system monitoring
        self.system_monitor.stop_monitoring()

        # Stop visualization
        if self.visualization_active:
            self.stop_visualization()

        # Save final metrics
        self.save_metrics()

        self.logger.info("✅ Monitoring system stopped")

    def update_training_metrics(self, metrics: Dict[str, float]):
        """Update training-specific metrics"""
        self.update_counter += 1

        # Add timestamp and update metrics
        timestamp = time.time()
        metrics['timestamp'] = timestamp
        metrics['training_duration'] = timestamp - self.training_start_time if self.training_start_time else 0

        self.metrics_collector.update_metrics(metrics, timestamp)

        # Safety monitoring
        if self.config.enable_safety_monitoring:
            violations = self.safety_monitor.check_safety_constraints(metrics)
            if violations:
                for violation in violations:
                    self.alert_system.trigger_alert(
                        "SAFETY_VIOLATION",
                        f"Safety constraint violated: {violation['metric']} = {violation['value']:.4f} > {violation['threshold']}",
                        violation
                    )

        # Check for training anomalies
        self._check_training_anomalies(metrics)

        # Periodic saves
        if self.update_counter % self.config.save_interval == 0:
            self.save_metrics()

    def _check_training_anomalies(self, metrics: Dict[str, float]):
        """Check for training anomalies and trigger alerts"""
        # Loss spike detection
        if 'total_loss' in metrics:
            loss_stats = self.metrics_collector.get_metric_statistics('total_loss', window_size=100)
            if loss_stats and 'mean' in loss_stats and 'std' in loss_stats:
                current_loss = metrics['total_loss']
                if current_loss > loss_stats['mean'] + self.config.training_loss_spike_threshold * loss_stats['std']:
                    self.alert_system.trigger_alert(
                        "TRAINING_ANOMALY",
                        f"Training loss spike detected: {current_loss:.4f} (mean: {loss_stats['mean']:.4f})",
                        {'current_loss': current_loss, 'loss_stats': loss_stats}
                    )

        # Success rate drop detection
        if 'success_rate' in metrics:
            sr_stats = self.metrics_collector.get_metric_statistics('success_rate', window_size=50)
            if sr_stats and 'mean' in sr_stats:
                current_sr = metrics['success_rate']
                if current_sr < sr_stats['mean'] * 0.7:  # 30% drop
                    self.alert_system.trigger_alert(
                        "PERFORMANCE_DROP",
                        f"Success rate dropped: {current_sr:.3f} (recent mean: {sr_stats['mean']:.3f})",
                        {'current_success_rate': current_sr, 'success_rate_stats': sr_stats}
                    )

    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        current_time = time.time()
        training_duration = current_time - self.training_start_time if self.training_start_time else 0

        # Key metrics statistics
        key_metrics = ['total_loss', 'success_rate', 'safety_score', 'cpu_usage', 'memory_usage']
        metrics_summary = {}

        for metric in key_metrics:
            stats = self.metrics_collector.get_metric_statistics(metric)
            if stats:
                metrics_summary[metric] = stats

        # System status
        system_status = {
            'training_duration': training_duration,
            'update_counter': self.update_counter,
            'monitoring_active': True,
            'last_update': current_time
        }

        # Safety report
        safety_report = self.safety_monitor.generate_safety_report()

        return {
            'timestamp': current_time,
            'system_status': system_status,
            'metrics_summary': metrics_summary,
            'safety_report': safety_report,
            'total_metrics_collected': len(self.metrics_collector.metrics_history)
        }

    def save_metrics(self):
        """Save metrics to disk"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save metrics history
        metrics_file = self.config.save_dir / f"metrics_{timestamp}.json"

        # Convert deque to list for JSON serialization
        metrics_data = {}
        with self.metrics_collector.lock:
            for metric_name, values in self.metrics_collector.metrics_history.items():
                metrics_data[metric_name] = list(values)

            timestamps = list(self.metrics_collector.timestamps)

        save_data = {
            'timestamp': timestamp,
            'metrics': metrics_data,
            'timestamps': timestamps,
            'training_summary': self.get_training_summary()
        }

        with open(metrics_file, 'w') as f:
            json.dump(save_data, f, indent=2)

        self.last_save_time = time.time()
        self.logger.info(f"📊 Metrics saved to {metrics_file}")

    def start_visualization(self):
        """Start real-time visualization dashboard"""
        if not self.config.enable_visualization:
            return

        try:
            plt.ion()  # Interactive mode
            self.fig, self.axes = plt.subplots(2, 3, figsize=self.config.figure_size)
            self.fig.suptitle('NEW PHASE 2 - Real-Time Training Monitor', fontsize=16, fontweight='bold')

            # Setup subplots
            self.axes = self.axes.flatten()
            subplot_titles = [
                'Training Loss', 'Success Rate', 'System Resources',
                'Safety Metrics', 'Architecture Performance', 'Training Progress'
            ]

            for i, title in enumerate(subplot_titles):
                self.axes[i].set_title(title)
                self.axes[i].grid(True, alpha=0.3)

            plt.tight_layout()
            self.visualization_active = True

            # Start animation
            self.animation = FuncAnimation(
                self.fig,
                self._update_plots,
                interval=int(self.config.visualization_update_interval * 1000),
                blit=False
            )

            plt.show(block=False)
            self.logger.info("📈 Visualization dashboard started")

        except Exception as e:
            self.logger.error(f"Failed to start visualization: {e}")
            self.visualization_active = False

    def stop_visualization(self):
        """Stop visualization dashboard"""
        if self.animation:
            self.animation.event_source.stop()
        if self.fig:
            plt.close(self.fig)
        self.visualization_active = False
        plt.ioff()

    def _update_plots(self, frame):
        """Update visualization plots"""
        if not self.visualization_active:
            return

        try:
            # Clear all axes
            for ax in self.axes:
                ax.clear()

            # Get recent data
            window_size = min(self.config.plot_window_size, len(self.metrics_collector.timestamps))
            if window_size < 2:
                return

            with self.metrics_collector.lock:
                recent_timestamps = list(self.metrics_collector.timestamps)[-window_size:]

                # Convert timestamps to relative time (minutes from start)
                if self.training_start_time and recent_timestamps:
                    time_axis = [(t - self.training_start_time) / 60.0 for t in recent_timestamps]
                else:
                    time_axis = list(range(len(recent_timestamps)))

            # Plot 1: Training Loss
            ax = self.axes[0]
            loss_metrics = ['total_loss', 'transformer_loss', 'diffusion_loss']
            for metric in loss_metrics:
                if metric in self.metrics_collector.metrics_history:
                    values = list(self.metrics_collector.metrics_history[metric])[-window_size:]
                    if len(values) == len(time_axis):
                        ax.plot(time_axis, values, label=metric.replace('_', ' ').title())
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Loss')
            ax.set_title('Training Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot 2: Success Rate
            ax = self.axes[1]
            if 'success_rate' in self.metrics_collector.metrics_history:
                values = list(self.metrics_collector.metrics_history['success_rate'])[-window_size:]
                if len(values) == len(time_axis):
                    ax.plot(time_axis, values, 'g-', linewidth=2)
                    ax.fill_between(time_axis, values, alpha=0.3, color='green')
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Success Rate')
            ax.set_title('Success Rate')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)

            # Plot 3: System Resources
            ax = self.axes[2]
            resource_metrics = ['cpu_usage', 'memory_usage']
            colors = ['red', 'blue']
            for metric, color in zip(resource_metrics, colors):
                if metric in self.metrics_collector.metrics_history:
                    values = list(self.metrics_collector.metrics_history[metric])[-window_size:]
                    if len(values) == len(time_axis):
                        ax.plot(time_axis, values, color=color, label=metric.replace('_', ' ').title())
            ax.axhline(y=self.config.cpu_threshold, color='red', linestyle='--', alpha=0.7, label='CPU Threshold')
            ax.axhline(y=self.config.memory_threshold, color='blue', linestyle='--', alpha=0.7, label='Memory Threshold')
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Usage (%)')
            ax.set_title('System Resources')
            ax.set_ylim(0, 100)
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot 4: Safety Metrics
            ax = self.axes[3]
            safety_metrics = ['safety_score', 'collision_rate']
            for metric in safety_metrics:
                if metric in self.metrics_collector.metrics_history:
                    values = list(self.metrics_collector.metrics_history[metric])[-window_size:]
                    if len(values) == len(time_axis):
                        ax.plot(time_axis, values, label=metric.replace('_', ' ').title())
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Safety Score')
            ax.set_title('Safety Metrics')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot 5: Architecture Performance
            ax = self.axes[4]
            arch_metrics = ['transformer_accuracy', 'diffusion_planning_error']
            for metric in arch_metrics:
                if metric in self.metrics_collector.metrics_history:
                    values = list(self.metrics_collector.metrics_history[metric])[-window_size:]
                    if len(values) == len(time_axis):
                        ax.plot(time_axis, values, label=metric.replace('_', ' ').title())
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Performance')
            ax.set_title('Architecture Performance')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot 6: Training Progress
            ax = self.axes[5]
            progress_metrics = ['episode_length', 'mean_reward']
            for metric in progress_metrics:
                if metric in self.metrics_collector.metrics_history:
                    values = list(self.metrics_collector.metrics_history[metric])[-window_size:]
                    if len(values) == len(time_axis):
                        ax.plot(time_axis, values, label=metric.replace('_', ' ').title())
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel('Progress')
            ax.set_title('Training Progress')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()

        except Exception as e:
            self.logger.error(f"Visualization update error: {e}")


def create_default_monitoring_config(save_dir: str = "monitoring_logs") -> MonitoringConfig:
    """Create default monitoring configuration for Phase 2"""
    return MonitoringConfig(
        save_dir=Path(save_dir),
        enable_system_monitoring=True,
        enable_visualization=True,
        enable_alerts=True,
        enable_safety_monitoring=True,
        metrics_update_interval=1.0,
        visualization_update_interval=5.0
    )


# Example usage and testing
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    # Create monitoring system
    config = create_default_monitoring_config()
    monitor = Phase2Monitor(config)

    print("🔍 NEW PHASE 2 Monitoring System Demo")
    print("=====================================")

    # Start monitoring
    monitor.start_monitoring()

    try:
        # Simulate training updates
        for i in range(100):
            # Simulate training metrics
            metrics = {
                'total_loss': 1.0 + 0.5 * np.exp(-i/20) + 0.1 * np.random.randn(),
                'success_rate': min(1.0, 0.1 + 0.8 * (i / 100) + 0.05 * np.random.randn()),
                'safety_score': 0.8 + 0.1 * np.random.randn(),
                'transformer_loss': 0.5 + 0.3 * np.exp(-i/15) + 0.05 * np.random.randn(),
                'diffusion_loss': 0.3 + 0.2 * np.exp(-i/25) + 0.05 * np.random.randn(),
                'mean_reward': -10 + 15 * (i / 100) + np.random.randn()
            }

            monitor.update_training_metrics(metrics)
            time.sleep(0.1)  # Fast demo

            # Print progress
            if i % 20 == 0:
                summary = monitor.get_training_summary()
                print(f"Step {i}: Success Rate = {metrics['success_rate']:.3f}, "
                      f"Total Loss = {metrics['total_loss']:.3f}")

    except KeyboardInterrupt:
        print("\nDemo interrupted by user")

    finally:
        # Stop monitoring
        monitor.stop_monitoring()
        print("✅ Monitoring demo completed")
