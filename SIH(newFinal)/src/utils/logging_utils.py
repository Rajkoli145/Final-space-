#!/usr/bin/env python3
"""
Logging Utilities for Autonomous Spacecraft Docking AI

This module provides comprehensive logging utilities specifically designed
for the spacecraft docking AI training system. It includes specialized
loggers, formatters, and handlers for different aspects of the training
process including performance metrics, debug information, and training
progress visualization.
"""

import logging
import sys
import os
from pathlib import Path
from typing import Optional, Union, Dict, Any
from datetime import datetime
import json
import traceback
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler


class SpacecraftFormatter(logging.Formatter):
    """Custom formatter for spacecraft docking AI logs."""

    def __init__(self):
        # Color codes for different log levels
        self.COLORS = {
            'DEBUG': '\033[36m',     # Cyan
            'INFO': '\033[32m',      # Green
            'WARNING': '\033[33m',   # Yellow
            'ERROR': '\033[31m',     # Red
            'CRITICAL': '\033[35m',  # Magenta
        }
        self.RESET = '\033[0m'

        # Spacecraft-themed emoji for log levels
        self.ICONS = {
            'DEBUG': '🔧',
            'INFO': '🚀',
            'WARNING': '⚠️',
            'ERROR': '🚨',
            'CRITICAL': '💥',
        }

        super().__init__()

    def format(self, record):
        """Format log record with spacecraft theme."""

        # Get color and icon for log level
        color = self.COLORS.get(record.levelname, '')
        icon = self.ICONS.get(record.levelname, '📡')
        reset = self.RESET if color else ''

        # Format timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')

        # Format the message
        if record.levelno >= logging.ERROR:
            # Include more detail for errors
            formatted_message = (
                f"{color}{icon} [{timestamp}] {record.levelname}{reset}\n"
                f"   🛰️  Module: {record.name}\n"
                f"   📍 Location: {record.filename}:{record.lineno}\n"
                f"   📝 Message: {record.getMessage()}{reset}"
            )
        else:
            # Standard format for other levels
            formatted_message = (
                f"{color}{icon} [{timestamp}] {record.levelname:<8} | "
                f"{record.name:<20} | {record.getMessage()}{reset}"
            )

        # Add exception info if present
        if record.exc_info:
            formatted_message += f"\n{color}🔥 Exception:{reset}\n{self.formatException(record.exc_info)}"

        return formatted_message


class TrainingMetricsHandler(logging.Handler):
    """Custom handler for training metrics logging."""

    def __init__(self, metrics_file: Path):
        super().__init__()
        self.metrics_file = metrics_file
        self.metrics_buffer = []

        # Create metrics file directory if it doesn't exist
        metrics_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, record):
        """Emit a training metrics record."""
        try:
            if hasattr(record, 'metrics'):
                # Extract metrics from log record
                metrics_data = {
                    'timestamp': record.created,
                    'step': getattr(record, 'step', 0),
                    'metrics': record.metrics
                }
                self.metrics_buffer.append(metrics_data)

                # Write to file periodically
                if len(self.metrics_buffer) >= 10:
                    self.flush_metrics()

        except Exception:
            self.handleError(record)

    def flush_metrics(self):
        """Flush metrics buffer to file."""
        if self.metrics_buffer:
            with open(self.metrics_file, 'a') as f:
                for metrics in self.metrics_buffer:
                    f.write(json.dumps(metrics) + '\n')
            self.metrics_buffer.clear()

    def close(self):
        """Close the handler and flush remaining metrics."""
        self.flush_metrics()
        super().close()


class StructuredLogger:
    """Structured logger for training events and metrics."""

    def __init__(self, name: str, log_dir: Path):
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Create structured log file
        self.structured_log_file = self.log_dir / f"{name}_structured.jsonl"

    def log_event(self, event_type: str, data: Dict[str, Any], step: Optional[int] = None):
        """Log a structured event."""
        event = {
            'timestamp': datetime.utcnow().isoformat(),
            'event_type': event_type,
            'step': step,
            'data': data
        }

        with open(self.structured_log_file, 'a') as f:
            f.write(json.dumps(event) + '\n')

    def log_training_step(self, step: int, metrics: Dict[str, float]):
        """Log training step metrics."""
        self.log_event('training_step', metrics, step)

    def log_episode_complete(self, episode: int, episode_metrics: Dict[str, Any]):
        """Log episode completion."""
        self.log_event('episode_complete', episode_metrics, episode)

    def log_model_checkpoint(self, step: int, model_path: str, metrics: Dict[str, float]):
        """Log model checkpoint event."""
        data = {
            'model_path': model_path,
            'metrics': metrics
        }
        self.log_event('model_checkpoint', data, step)

    def log_curriculum_advance(self, step: int, old_difficulty: float, new_difficulty: float):
        """Log curriculum learning advancement."""
        data = {
            'old_difficulty': old_difficulty,
            'new_difficulty': new_difficulty
        }
        self.log_event('curriculum_advance', data, step)


def setup_training_logger(name: str,
                         log_file: Optional[Union[str, Path]] = None,
                         log_level: int = logging.INFO,
                         console_output: bool = True,
                         structured_logging: bool = True,
                         max_file_size: int = 10 * 1024 * 1024,  # 10MB
                         backup_count: int = 5) -> logging.Logger:
    """
    Set up a comprehensive training logger for spacecraft AI.

    Args:
        name: Logger name
        log_file: Path to log file (optional)
        log_level: Logging level
        console_output: Whether to output to console
        structured_logging: Whether to include structured logging
        max_file_size: Maximum file size before rotation (bytes)
        backup_count: Number of backup files to keep

    Returns:
        Configured logger instance
    """

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Clear existing handlers to avoid duplication
    logger.handlers.clear()

    # Custom formatter
    formatter = SpacecraftFormatter()

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler with rotation
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            str(log_path),
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        file_handler.setLevel(log_level)

        # Simple formatter for file (no colors/emojis)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # Add metrics handler
        metrics_file = log_path.parent / f"{name}_metrics.jsonl"
        metrics_handler = TrainingMetricsHandler(metrics_file)
        logger.addHandler(metrics_handler)

    # Prevent propagation to root logger
    logger.propagate = False

    return logger


def setup_experiment_logging(experiment_dir: Union[str, Path],
                           experiment_name: str,
                           log_level: int = logging.INFO) -> Dict[str, logging.Logger]:
    """
    Set up comprehensive logging for a training experiment.

    Args:
        experiment_dir: Directory for experiment logs
        experiment_name: Name of the experiment
        log_level: Logging level

    Returns:
        Dictionary of configured loggers
    """

    exp_dir = Path(experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create log subdirectories
    (exp_dir / "logs").mkdir(exist_ok=True)
    (exp_dir / "metrics").mkdir(exist_ok=True)
    (exp_dir / "debug").mkdir(exist_ok=True)

    loggers = {}

    # Main training logger
    loggers['training'] = setup_training_logger(
        name='spacecraft_training',
        log_file=exp_dir / "logs" / "training.log",
        log_level=log_level
    )

    # Environment logger
    loggers['environment'] = setup_training_logger(
        name='spacecraft_env',
        log_file=exp_dir / "logs" / "environment.log",
        log_level=log_level
    )

    # Agent logger
    loggers['agent'] = setup_training_logger(
        name='spacecraft_agent',
        log_file=exp_dir / "logs" / "agent.log",
        log_level=log_level
    )

    # Performance logger (more detailed metrics)
    loggers['performance'] = setup_training_logger(
        name='spacecraft_performance',
        log_file=exp_dir / "metrics" / "performance.log",
        log_level=logging.DEBUG
    )

    # Debug logger (for development and troubleshooting)
    loggers['debug'] = setup_training_logger(
        name='spacecraft_debug',
        log_file=exp_dir / "debug" / "debug.log",
        log_level=logging.DEBUG
    )

    # Set up structured logger
    structured_logger = StructuredLogger('spacecraft_structured', exp_dir / "logs")

    # Add structured logger to the collection
    loggers['structured'] = structured_logger

    # Log experiment start
    loggers['training'].info("="*80)
    loggers['training'].info(f"🚀 AUTONOMOUS SPACECRAFT DOCKING AI EXPERIMENT: {experiment_name}")
    loggers['training'].info(f"📁 Experiment directory: {exp_dir}")
    loggers['training'].info(f"⏰ Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    loggers['training'].info("="*80)

    return loggers


def log_system_info(logger: logging.Logger):
    """Log system information for debugging and reproducibility."""

    import platform
    import psutil
    import torch

    try:
        logger.info("🖥️  SYSTEM INFORMATION")
        logger.info(f"   Platform: {platform.platform()}")
        logger.info(f"   Python: {platform.python_version()}")
        logger.info(f"   CPU: {platform.processor()}")
        logger.info(f"   CPU Cores: {psutil.cpu_count()} ({psutil.cpu_count(logical=False)} physical)")
        logger.info(f"   RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
        logger.info(f"   PyTorch: {torch.__version__}")
        logger.info(f"   CUDA Available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            logger.info(f"   CUDA Device: {torch.cuda.get_device_name()}")
            logger.info(f"   CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")

    except ImportError as e:
        logger.warning(f"Could not import required module for system info: {e}")
    except Exception as e:
        logger.warning(f"Error collecting system info: {e}")


def log_training_config(logger: logging.Logger, config: Dict[str, Any]):
    """Log training configuration for reproducibility."""

    logger.info("⚙️  TRAINING CONFIGURATION")
    for key, value in config.items():
        if isinstance(value, dict):
            logger.info(f"   {key}:")
            for subkey, subvalue in value.items():
                logger.info(f"      {subkey}: {subvalue}")
        else:
            logger.info(f"   {key}: {value}")


def log_model_info(logger: logging.Logger, model, total_params: Optional[int] = None):
    """Log model architecture information."""

    logger.info("🧠 MODEL INFORMATION")
    logger.info(f"   Model type: {type(model).__name__}")

    if total_params is not None:
        logger.info(f"   Total parameters: {total_params:,}")

    if hasattr(model, 'policy'):
        logger.info(f"   Policy type: {type(model.policy).__name__}")


def create_training_summary(log_dir: Path) -> Dict[str, Any]:
    """Create a training summary from log files."""

    summary = {
        'experiment_info': {},
        'training_metrics': {},
        'performance_stats': {},
        'errors': []
    }

    try:
        # Parse structured logs
        structured_log_file = log_dir / "logs" / "spacecraft_structured_structured.jsonl"
        if structured_log_file.exists():
            events = []
            with open(structured_log_file, 'r') as f:
                for line in f:
                    try:
                        events.append(json.loads(line))
                    except:
                        continue

            # Extract key metrics
            training_steps = [e for e in events if e.get('event_type') == 'training_step']
            episodes = [e for e in events if e.get('event_type') == 'episode_complete']
            checkpoints = [e for e in events if e.get('event_type') == 'model_checkpoint']

            summary['training_metrics'] = {
                'total_training_steps': len(training_steps),
                'total_episodes': len(episodes),
                'model_checkpoints': len(checkpoints)
            }

            if training_steps:
                final_step = training_steps[-1]
                summary['performance_stats'] = final_step.get('data', {})

    except Exception as e:
        summary['errors'].append(f"Error parsing logs: {str(e)}")

    return summary


class TrainingProgressLogger:
    """Logger specifically for tracking training progress with rich output."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.start_time = None
        self.last_update = None
        self.step_times = []

    def start_training(self, total_steps: int):
        """Log training start."""
        self.start_time = datetime.now()
        self.last_update = self.start_time

        self.logger.info("🚀 TRAINING STARTED")
        self.logger.info(f"   Total steps: {total_steps:,}")
        self.logger.info(f"   Start time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    def log_step(self, current_step: int, total_steps: int, metrics: Dict[str, float]):
        """Log training step progress."""
        current_time = datetime.now()

        if self.last_update:
            step_time = (current_time - self.last_update).total_seconds()
            self.step_times.append(step_time)

            # Keep only recent step times for average calculation
            if len(self.step_times) > 100:
                self.step_times = self.step_times[-100:]

        # Calculate progress
        progress = current_step / total_steps
        elapsed_time = (current_time - self.start_time).total_seconds() if self.start_time else 0

        # Estimate remaining time
        if self.step_times and progress > 0:
            avg_step_time = sum(self.step_times) / len(self.step_times)
            remaining_steps = total_steps - current_step
            estimated_remaining = remaining_steps * avg_step_time
        else:
            estimated_remaining = 0

        # Format progress bar
        bar_length = 30
        filled_length = int(bar_length * progress)
        bar = "█" * filled_length + "░" * (bar_length - filled_length)

        # Log progress
        self.logger.info(
            f"🚀 Step {current_step:,}/{total_steps:,} "
            f"[{bar}] {progress:.1%} | "
            f"⏱️ {elapsed_time/3600:.1f}h elapsed | "
            f"🕒 {estimated_remaining/3600:.1f}h remaining"
        )

        # Log key metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.logger.info(f"   📊 {key}: {value:.4f}")

        self.last_update = current_time

    def finish_training(self, final_metrics: Dict[str, float]):
        """Log training completion."""
        end_time = datetime.now()
        total_time = (end_time - self.start_time).total_seconds() if self.start_time else 0

        self.logger.info("🎉 TRAINING COMPLETED!")
        self.logger.info(f"   Total time: {total_time/3600:.2f} hours")
        self.logger.info(f"   End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

        # Log final metrics
        self.logger.info("📊 FINAL METRICS:")
        for key, value in final_metrics.items():
            if isinstance(value, (int, float)):
                self.logger.info(f"   {key}: {value:.4f}")


# Exception handling utilities

def log_exception(logger: logging.Logger, exception: Exception, context: str = ""):
    """Log exception with detailed information."""

    logger.error(f"🚨 EXCEPTION OCCURRED {context}")
    logger.error(f"   Exception type: {type(exception).__name__}")
    logger.error(f"   Exception message: {str(exception)}")
    logger.error(f"   Traceback:")

    # Log full traceback
    tb_lines = traceback.format_exc().split('\n')
    for line in tb_lines:
        if line.strip():
            logger.error(f"      {line}")


def setup_error_handlers(loggers: Dict[str, logging.Logger]):
    """Set up global exception handlers that use the logging system."""

    def handle_exception(exc_type, exc_value, exc_traceback):
        """Handle uncaught exceptions."""
        if issubclass(exc_type, KeyboardInterrupt):
            # Don't log keyboard interrupts
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger = loggers.get('debug', loggers.get('training'))
        if logger:
            log_exception(logger, exc_value, "in main thread")

    sys.excepthook = handle_exception


# Configuration validation
def validate_logging_config(config: Dict[str, Any]) -> bool:
    """Validate logging configuration."""

    required_fields = ['log_level', 'log_dir']

    for field in required_fields:
        if field not in config:
            print(f"Error: Missing required logging config field: {field}")
            return False

    # Validate log level
    if isinstance(config['log_level'], str):
        try:
            config['log_level'] = getattr(logging, config['log_level'].upper())
        except AttributeError:
            print(f"Error: Invalid log level: {config['log_level']}")
            return False

    return True
