"""
MLOps Continuous Learning System
===============================

This module provides MLOps capabilities for continuous learning, model management,
and automated retraining based on mission data and performance feedback.

Key Features:
- Continuous learning from mission telemetry
- Automated model retraining and validation
- A/B testing for model improvements
- Model versioning and deployment management
- Performance monitoring and drift detection
- Federated learning across spacecraft fleet
- Real-time model updates and rollback

Author: Spacecraft Docking AI Team
Date: 2024
Version: 1.0
"""

import numpy as np
import time
import threading
import queue
import logging
import json
import pickle
import hashlib
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from abc import ABC, abstractmethod
from enum import Enum
import uuid
import sqlite3
import os
import shutil
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import wandb
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.model_selection import train_test_split
import joblib
from concurrent.futures import ThreadPoolExecutor, Future

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    """Model deployment status"""
    DEVELOPMENT = "DEVELOPMENT"
    TESTING = "TESTING"
    STAGING = "STAGING"
    PRODUCTION = "PRODUCTION"
    DEPRECATED = "DEPRECATED"
    FAILED = "FAILED"


class LearningMode(Enum):
    """Learning modes for continuous learning"""
    ONLINE = "ONLINE"           # Real-time learning
    BATCH = "BATCH"             # Periodic batch learning
    FEDERATED = "FEDERATED"     # Distributed learning across fleet
    TRANSFER = "TRANSFER"       # Transfer learning from base model
    REINFORCEMENT = "REINFORCEMENT"  # Online RL updates


class DataQuality(Enum):
    """Data quality levels"""
    EXCELLENT = 5
    GOOD = 4
    ACCEPTABLE = 3
    POOR = 2
    UNUSABLE = 1


@dataclass
class ModelVersion:
    """Represents a model version"""
    model_id: str
    version: str
    status: ModelStatus
    creation_time: float
    model_path: str
    metadata: Dict[str, Any]
    performance_metrics: Dict[str, float]
    training_config: Dict[str, Any]
    data_hash: str
    parent_version: Optional[str] = None
    deployment_time: Optional[float] = None
    rollback_time: Optional[float] = None


@dataclass
class TrainingData:
    """Training data sample"""
    sample_id: str
    timestamp: float
    spacecraft_id: str
    mission_id: str
    state_vector: np.ndarray
    action_vector: np.ndarray
    reward: float
    next_state_vector: np.ndarray
    done: bool
    success: bool
    quality_score: DataQuality
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerformanceMetric:
    """Performance tracking metric"""
    metric_name: str
    value: float
    timestamp: float
    model_version: str
    context: Dict[str, Any]


class DataCollector:
    """Collects and manages training data from spacecraft operations"""

    def __init__(self, database_path: str, max_samples: int = 1000000):
        self.database_path = database_path
        self.max_samples = max_samples
        self.data_queue = queue.Queue()
        self.processing_thread = None
        self.shutdown_event = threading.Event()

        # Data quality filters
        self.quality_filters = {
            'min_mission_duration': 10.0,  # seconds
            'max_velocity_error': 5.0,     # m/s
            'min_success_rate': 0.3,       # 30% minimum success rate
            'max_data_age': 86400 * 7      # 1 week
        }

        self._initialize_database()

    def _initialize_database(self) -> None:
        """Initialize SQLite database for data storage"""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_data (
                sample_id TEXT PRIMARY KEY,
                timestamp REAL,
                spacecraft_id TEXT,
                mission_id TEXT,
                state_vector TEXT,
                action_vector TEXT,
                reward REAL,
                next_state_vector TEXT,
                done INTEGER,
                success INTEGER,
                quality_score INTEGER,
                metadata TEXT
            )
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp ON training_data(timestamp);
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_spacecraft ON training_data(spacecraft_id);
        ''')

        conn.commit()
        conn.close()

    def start_collection(self) -> None:
        """Start data collection thread"""
        self.processing_thread = threading.Thread(target=self._process_data_queue)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        logger.info("Data collection started")

    def stop_collection(self) -> None:
        """Stop data collection"""
        self.shutdown_event.set()
        if self.processing_thread:
            self.processing_thread.join(timeout=5)
        logger.info("Data collection stopped")

    def add_sample(self, sample: TrainingData) -> None:
        """Add training sample to collection queue"""
        try:
            self.data_queue.put(sample, timeout=1.0)
        except queue.Full:
            logger.warning("Data queue full, dropping sample")

    def get_training_batch(self, batch_size: int,
                          min_quality: DataQuality = DataQuality.ACCEPTABLE) -> List[TrainingData]:
        """Get batch of training data"""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM training_data
            WHERE quality_score >= ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (min_quality.value, batch_size))

        rows = cursor.fetchall()
        conn.close()

        samples = []
        for row in rows:
            sample = TrainingData(
                sample_id=row[0],
                timestamp=row[1],
                spacecraft_id=row[2],
                mission_id=row[3],
                state_vector=np.frombuffer(bytes.fromhex(row[4]), dtype=np.float32),
                action_vector=np.frombuffer(bytes.fromhex(row[5]), dtype=np.float32),
                reward=row[6],
                next_state_vector=np.frombuffer(bytes.fromhex(row[7]), dtype=np.float32),
                done=bool(row[8]),
                success=bool(row[9]),
                quality_score=DataQuality(row[10]),
                metadata=json.loads(row[11])
            )
            samples.append(sample)

        return samples

    def get_data_statistics(self) -> Dict[str, Any]:
        """Get statistics about collected data"""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        # Total samples
        cursor.execute('SELECT COUNT(*) FROM training_data')
        total_samples = cursor.fetchone()[0]

        # Quality distribution
        cursor.execute('''
            SELECT quality_score, COUNT(*)
            FROM training_data
            GROUP BY quality_score
        ''')
        quality_dist = dict(cursor.fetchall())

        # Success rate
        cursor.execute('SELECT AVG(success) FROM training_data')
        success_rate = cursor.fetchone()[0] or 0.0

        # Data age
        cursor.execute('''
            SELECT MIN(timestamp), MAX(timestamp)
            FROM training_data
        ''')
        min_time, max_time = cursor.fetchone()

        conn.close()

        return {
            'total_samples': total_samples,
            'quality_distribution': quality_dist,
            'success_rate': success_rate,
            'data_age_range': (min_time, max_time),
            'data_span_hours': (max_time - min_time) / 3600 if max_time and min_time else 0
        }

    def _process_data_queue(self) -> None:
        """Process incoming data samples"""
        while not self.shutdown_event.is_set():
            try:
                sample = self.data_queue.get(timeout=1.0)

                # Apply quality filters
                if self._passes_quality_filters(sample):
                    self._store_sample(sample)
                else:
                    logger.debug(f"Sample {sample.sample_id} filtered out due to quality")

                # Manage database size
                self._manage_database_size()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing data sample: {e}")

    def _passes_quality_filters(self, sample: TrainingData) -> bool:
        """Check if sample passes quality filters"""
        # Check data age
        current_time = time.time()
        if current_time - sample.timestamp > self.quality_filters['max_data_age']:
            return False

        # Check velocity error (simplified)
        velocity_magnitude = np.linalg.norm(sample.state_vector[3:6])  # Assuming velocity is indices 3-6
        if velocity_magnitude > self.quality_filters['max_velocity_error']:
            return False

        # Check quality score
        if sample.quality_score.value < DataQuality.ACCEPTABLE.value:
            return False

        return True

    def _store_sample(self, sample: TrainingData) -> None:
        """Store sample in database"""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        try:
            cursor.execute('''
                INSERT OR REPLACE INTO training_data
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                sample.sample_id,
                sample.timestamp,
                sample.spacecraft_id,
                sample.mission_id,
                sample.state_vector.tobytes().hex(),
                sample.action_vector.tobytes().hex(),
                sample.reward,
                sample.next_state_vector.tobytes().hex(),
                int(sample.done),
                int(sample.success),
                sample.quality_score.value,
                json.dumps(sample.metadata)
            ))

            conn.commit()

        except Exception as e:
            logger.error(f"Failed to store sample {sample.sample_id}: {e}")
        finally:
            conn.close()

    def _manage_database_size(self) -> None:
        """Manage database size by removing old samples"""
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        # Check current size
        cursor.execute('SELECT COUNT(*) FROM training_data')
        current_size = cursor.fetchone()[0]

        if current_size > self.max_samples:
            # Remove oldest 10% of samples
            remove_count = int(self.max_samples * 0.1)
            cursor.execute('''
                DELETE FROM training_data
                WHERE sample_id IN (
                    SELECT sample_id FROM training_data
                    ORDER BY timestamp ASC
                    LIMIT ?
                )
            ''', (remove_count,))

            conn.commit()
            logger.info(f"Removed {remove_count} old samples from database")

        conn.close()


class ModelManager:
    """Manages model versions and deployments"""

    def __init__(self, models_directory: str):
        self.models_directory = Path(models_directory)
        self.models_directory.mkdir(exist_ok=True)

        self.models_db = self.models_directory / "models.db"
        self.active_models = {}  # model_id -> ModelVersion

        self._initialize_models_database()

    def _initialize_models_database(self) -> None:
        """Initialize models database"""
        conn = sqlite3.connect(self.models_db)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_versions (
                model_id TEXT,
                version TEXT,
                status TEXT,
                creation_time REAL,
                model_path TEXT,
                metadata TEXT,
                performance_metrics TEXT,
                training_config TEXT,
                data_hash TEXT,
                parent_version TEXT,
                deployment_time REAL,
                rollback_time REAL,
                PRIMARY KEY (model_id, version)
            )
        ''')

        conn.commit()
        conn.close()

    def register_model(self, model_version: ModelVersion) -> bool:
        """Register a new model version"""
        try:
            conn = sqlite3.connect(self.models_db)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO model_versions VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                model_version.model_id,
                model_version.version,
                model_version.status.value,
                model_version.creation_time,
                model_version.model_path,
                json.dumps(model_version.metadata),
                json.dumps(model_version.performance_metrics),
                json.dumps(model_version.training_config),
                model_version.data_hash,
                model_version.parent_version,
                model_version.deployment_time,
                model_version.rollback_time
            ))

            conn.commit()
            conn.close()

            logger.info(f"Registered model {model_version.model_id} v{model_version.version}")
            return True

        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            return False

    def deploy_model(self, model_id: str, version: str) -> bool:
        """Deploy a model version to production"""
        try:
            # Get model version
            model_version = self.get_model_version(model_id, version)
            if not model_version:
                logger.error(f"Model {model_id} v{version} not found")
                return False

            # Update status
            model_version.status = ModelStatus.PRODUCTION
            model_version.deployment_time = time.time()

            # Update in database
            conn = sqlite3.connect(self.models_db)
            cursor = conn.cursor()

            cursor.execute('''
                UPDATE model_versions
                SET status = ?, deployment_time = ?
                WHERE model_id = ? AND version = ?
            ''', (ModelStatus.PRODUCTION.value, model_version.deployment_time, model_id, version))

            conn.commit()
            conn.close()

            # Add to active models
            self.active_models[model_id] = model_version

            logger.info(f"Deployed model {model_id} v{version} to production")
            return True

        except Exception as e:
            logger.error(f"Failed to deploy model: {e}")
            return False

    def rollback_model(self, model_id: str, target_version: Optional[str] = None) -> bool:
        """Rollback model to previous version"""
        try:
            current_model = self.active_models.get(model_id)
            if not current_model:
                logger.error(f"No active model found for {model_id}")
                return False

            # Find target version
            if target_version is None:
                target_version = current_model.parent_version

            if not target_version:
                logger.error(f"No rollback target for model {model_id}")
                return False

            # Deploy target version
            success = self.deploy_model(model_id, target_version)

            if success:
                # Mark current version as rolled back
                current_model.status = ModelStatus.DEPRECATED
                current_model.rollback_time = time.time()

                conn = sqlite3.connect(self.models_db)
                cursor = conn.cursor()

                cursor.execute('''
                    UPDATE model_versions
                    SET status = ?, rollback_time = ?
                    WHERE model_id = ? AND version = ?
                ''', (ModelStatus.DEPRECATED.value, current_model.rollback_time,
                      model_id, current_model.version))

                conn.commit()
                conn.close()

                logger.info(f"Rolled back model {model_id} to version {target_version}")

            return success

        except Exception as e:
            logger.error(f"Failed to rollback model: {e}")
            return False

    def get_model_version(self, model_id: str, version: str) -> Optional[ModelVersion]:
        """Get specific model version"""
        conn = sqlite3.connect(self.models_db)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM model_versions
            WHERE model_id = ? AND version = ?
        ''', (model_id, version))

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return ModelVersion(
            model_id=row[0],
            version=row[1],
            status=ModelStatus(row[2]),
            creation_time=row[3],
            model_path=row[4],
            metadata=json.loads(row[5]),
            performance_metrics=json.loads(row[6]),
            training_config=json.loads(row[7]),
            data_hash=row[8],
            parent_version=row[9],
            deployment_time=row[10],
            rollback_time=row[11]
        )

    def list_models(self) -> List[ModelVersion]:
        """List all model versions"""
        conn = sqlite3.connect(self.models_db)
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM model_versions ORDER BY creation_time DESC')
        rows = cursor.fetchall()
        conn.close()

        models = []
        for row in rows:
            models.append(ModelVersion(
                model_id=row[0],
                version=row[1],
                status=ModelStatus(row[2]),
                creation_time=row[3],
                model_path=row[4],
                metadata=json.loads(row[5]),
                performance_metrics=json.loads(row[6]),
                training_config=json.loads(row[7]),
                data_hash=row[8],
                parent_version=row[9],
                deployment_time=row[10],
                rollback_time=row[11]
            ))

        return models


class ContinuousLearner:
    """Main continuous learning system"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Initialize components
        self.data_collector = DataCollector(
            config['data_db_path'],
            config.get('max_samples', 1000000)
        )

        self.model_manager = ModelManager(config['models_directory'])

        # Learning configuration
        self.learning_config = {
            'batch_size': config.get('batch_size', 256),
            'learning_rate': config.get('learning_rate', 1e-4),
            'update_frequency': config.get('update_frequency', 3600),  # 1 hour
            'validation_split': config.get('validation_split', 0.2),
            'min_samples_for_update': config.get('min_samples_for_update', 1000),
            'performance_threshold': config.get('performance_threshold', 0.05),
            'max_training_time': config.get('max_training_time', 1800)  # 30 minutes
        }

        # Training state
        self.training_thread = None
        self.monitoring_thread = None
        self.shutdown_event = threading.Event()
        self.last_training_time = 0

        # Performance tracking
        self.performance_history = []
        self.current_baseline = None

    def start(self) -> bool:
        """Start continuous learning system"""
        try:
            # Start data collection
            self.data_collector.start_collection()

            # Start background threads
            self.training_thread = threading.Thread(target=self._continuous_training_loop)
            self.monitoring_thread = threading.Thread(target=self._performance_monitoring_loop)

            self.training_thread.daemon = True
            self.monitoring_thread.daemon = True

            self.training_thread.start()
            self.monitoring_thread.start()

            logger.info("Continuous learning system started")
            return True

        except Exception as e:
            logger.error(f"Failed to start continuous learning: {e}")
            return False

    def stop(self) -> None:
        """Stop continuous learning system"""
        logger.info("Stopping continuous learning system...")

        self.shutdown_event.set()
        self.data_collector.stop_collection()

        # Wait for threads
        if self.training_thread:
            self.training_thread.join(timeout=10)
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)

        logger.info("Continuous learning system stopped")

    def add_mission_data(self, mission_data: List[TrainingData]) -> None:
        """Add mission data for learning"""
        for sample in mission_data:
            self.data_collector.add_sample(sample)

    def trigger_training(self, force: bool = False) -> bool:
        """Trigger training update"""
        try:
            if not force:
                # Check if enough time has passed
                if time.time() - self.last_training_time < self.learning_config['update_frequency']:
                    logger.debug("Training frequency not met, skipping")
                    return False

                # Check if enough new samples
                stats = self.data_collector.get_data_statistics()
                if stats['total_samples'] < self.learning_config['min_samples_for_update']:
                    logger.debug("Not enough samples for training update")
                    return False

            return self._perform_training_update()

        except Exception as e:
            logger.error(f"Failed to trigger training: {e}")
            return False

    def evaluate_model_performance(self, model_id: str, version: str,
                                 test_data: List[TrainingData]) -> Dict[str, float]:
        """Evaluate model performance on test data"""
        try:
            # Load model
            model_version = self.model_manager.get_model_version(model_id, version)
            if not model_version:
                raise ValueError(f"Model {model_id} v{version} not found")

            # Load PyTorch model
            model = torch.load(model_version.model_path)
            model.eval()

            # Prepare test data
            X_test = np.array([sample.state_vector for sample in test_data])
            y_test = np.array([sample.action_vector for sample in test_data])

            # Make predictions
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_test)
                predictions = model(X_tensor).numpy()

            # Calculate metrics
            mse = mean_squared_error(y_test, predictions)
            mae = np.mean(np.abs(y_test - predictions))

            # Success rate on test missions
            success_rate = np.mean([sample.success for sample in test_data])

            metrics = {
                'mse': float(mse),
                'mae': float(mae),
                'success_rate': float(success_rate),
                'test_samples': len(test_data)
            }

            logger.info(f"Model {model_id} v{version} performance: {metrics}")
            return metrics

        except Exception as e:
            logger.error(f"Failed to evaluate model performance: {e}")
            return {}

    def _continuous_training_loop(self) -> None:
        """Continuous training loop"""
        while not self.shutdown_event.is_set():
            try:
                # Check if training should be triggered
                if self._should_trigger_training():
                    self.trigger_training()

                # Wait for next check
                time.sleep(self.learning_config['update_frequency'] / 10)  # Check 10 times per interval

            except Exception as e:
                logger.error(f"Error in continuous training loop: {e}")
                time.sleep(60)  # Wait 1 minute on error

    def _performance_monitoring_loop(self) -> None:
        """Monitor model performance"""
        while not self.shutdown_event.is_set():
            try:
                # Get recent performance data
                recent_data = self.data_collector.get_training_batch(100, DataQuality.GOOD)

                if len(recent_data) >= 10:  # Need minimum samples
                    # Evaluate current production models
                    for model_id, model_version in self.model_manager.active_models.items():
                        metrics = self.evaluate_model_performance(
                            model_id, model_version.version, recent_data
                        )

                        # Track performance
                        performance_record = PerformanceMetric(
                            metric_name="success_rate",
                            value=metrics.get('success_rate', 0.0),
                            timestamp=time.time(),
                            model_version=f"{model_id}_v{model_version.version}",
                            context={'sample_count': len(recent_data)}
                        )

                        self.performance_history.append(performance_record)

                        # Check for performance degradation
                        if self._detect_performance_drift(model_id):
                            logger.warning(f"Performance drift detected for model {model_id}")
                            self.trigger_training(force=True)

                time.sleep(300)  # Check every 5 minutes

            except Exception as e:
                logger.error(f"Error in performance monitoring: {e}")
                time.sleep(60)

    def _should_trigger_training(self) -> bool:
        """Check if training should be triggered"""
        # Time-based trigger
        time_since_last = time.time() - self.last_training_time
        if time_since_last >= self.learning_config['update_frequency']:
            return True

        # Data-based trigger
        stats = self.data_collector.get_data_statistics()
        if stats['total_samples'] >= self.learning_config['min_samples_for_update'] * 2:
            return True

        # Performance-based trigger
        if len(self.performance_history) > 10:
            recent_performance = np.mean([p.value for p in self.performance_history[-5:]])
            historical_performance = np.mean([p.value for p in self.performance_history[-20:-5]])

            if historical_performance - recent_performance > self.learning_config['performance_threshold']:
                return True

        return False

    def _perform_training_update(self) -> bool:
        """Perform model training update"""
        try:
            logger.info("Starting training update...")

            # Get training data
            training_samples = self.data_collector.get_training_batch(
                self.learning_config['batch_size'] * 10,  # Get more for train/val split
                DataQuality.GOOD
            )

            if len(training_samples) < self.learning_config['min_samples_for_update']:
                logger.warning("Insufficient training samples")
                return False

            # Prepare data
            X = np.array([sample.state_vector for sample in training_samples])
            y = np.array([sample.action_vector for sample in training_samples])

            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=self.learning_config['validation_split'], random_state=42
            )

            # Create new model version
            new_version = self._train_new_model(X_train, y_train, X_val, y_val, training_samples)

            if new_version:
                # Register new model
                self.model_manager.register_model(new_version)

                # Evaluate against current production model
                if self._should_deploy_new_model(new_version):
                    self.model_manager.deploy_model(new_version.model_id, new_version.version)
                    logger.info(f"Deployed new model version {new_version.version}")

                self.last_training_time = time.time()
                return True

            return False

        except Exception as e:
            logger.error(f"Training update failed: {e}")
            return False

    def _train_new_model(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray,
                        training_samples: List[TrainingData]) -> Optional[ModelVersion]:
        """Train new model version"""
        try:
            # Create model architecture (simplified neural network)
            model = nn.Sequential(
                nn.Linear(X_train.shape[1], 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, y_train.shape[1])
            )

            # Training configuration
            optimizer = torch.optim.Adam(model.parameters(),
                                       lr=self.learning_config['learning_rate'])
            criterion = nn.MSELoss()

            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train)
            y_train_tensor = torch.FloatTensor(y_train)
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.FloatTensor(y_val)

            # Training loop
            model.train()
            start_time = time.time()
            best_val_loss = float('inf')
            patience_counter = 0

            for epoch in range(1000):  # Max epochs
                # Check training time limit
                if time.time() - start_time > self.learning_config['max_training_time']:
                    logger.info("Training time limit reached")
                    break

                # Forward pass
                optimizer.zero_grad()
                outputs = model(X_train_tensor)
                loss = criterion(outputs, y_train_tensor)

                # Backward pass
                loss.backward()
                optimizer.step()

                # Validation
                if epoch % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        val_outputs = model(X_val_tensor)
                        val_loss = criterion(val_outputs, y_val_tensor).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    # Early stopping
                    if patience_counter >= 10:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break

                    model.train()

            # Create model version
            model_id = "spacecraft_docking_ai"
            version = f"v{int(time.time())}"
            model_path = str(self.model_manager.models_directory / f"{model_id}_{version}.pth")

            # Save model
            torch.save(model, model_path)

            # Calculate data hash
            data_hash = hashlib.sha256(str([s.sample_id for s in training_samples]).encode()).hexdigest()

            # Performance metrics
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                final_val_loss = criterion(val_outputs, y_val_tensor).item()

            performance_metrics = {
                'validation_loss': float(final_val_loss),
                'training_samples': len(training_samples),
                'training_time': time.time() - start_time,
                'epochs_trained': epoch + 1
            }

            # Create ModelVersion object
            model_version = ModelVersion(
                model_id=model_id,
                version=version,
                status=ModelStatus.TESTING,
                creation_time=time.time(),
                model_path=model_path,
                metadata={
                    'training_config': self.learning_config.copy(),
                    'architecture': 'feedforward_nn',
                    'input_dim': X_train.shape[1],
                    'output_dim': y_train.shape[1]
                },
                performance_metrics=performance_metrics,
                training_config=self.learning_config.copy(),
                data_hash=data_hash,
                parent_version=self._get_current_production_version(model_id)
            )

            logger.info(f"Trained new model version {version} with validation loss {final_val_loss:.4f}")
            return model_version

        except Exception as e:
            logger.error(f"Failed to train new model: {e}")
            return None

    def _should_deploy_new_model(self, new_version: ModelVersion) -> bool:
        """Determine if new model should be deployed"""
        try:
            # Get current production model
            current_production = None
            for model_id, model_version in self.model_manager.active_models.items():
                if model_version.model_id == new_version.model_id:
                    current_production = model_version
                    break

            if not current_production:
                # No current production model, deploy new one
                return True

            # Compare performance metrics
            new_val_loss = new_version.performance_metrics.get('validation_loss', float('inf'))
            current_val_loss = current_production.performance_metrics.get('validation_loss', float('inf'))

            # Deploy if new model is significantly better
            improvement = (current_val_loss - new_val_loss) / current_val_loss
            if improvement > self.learning_config['performance_threshold']:
                logger.info(f"New model shows {improvement:.3f} improvement, deploying")
                return True

            logger.info(f"New model improvement {improvement:.3f} below threshold, keeping current model")
            return False

        except Exception as e:
            logger.error(f"Failed to evaluate deployment decision: {e}")
            return False

    def _get_current_production_version(self, model_id: str) -> Optional[str]:
        """Get current production version for model"""
        current_model = self.model_manager.active_models.get(model_id)
        return current_model.version if current_model else None

    def _detect_performance_drift(self, model_id: str) -> bool:
        """Detect if model performance has drifted"""
        if len(self.performance_history) < 20:
            return False

        # Get recent and historical performance for this model
        model_metrics = [p for p in self.performance_history if model_id in p.model_version]

        if len(model_metrics) < 20:
            return False

        # Compare recent vs historical performance
        recent_performance = np.mean([p.value for p in model_metrics[-5:]])
        historical_performance = np.mean([p.value for p in model_metrics[-20:-5]])

        # Check for significant degradation
        degradation = historical_performance - recent_performance
        threshold = self.learning_config['performance_threshold']

        return degradation > threshold


class ABTestManager:
    """Manages A/B testing for model deployments"""

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.active_tests = {}
        self.test_results = {}

    def create_ab_test(self, test_name: str, model_a: str, model_b: str,
                      traffic_split: float = 0.5, duration_hours: float = 24) -> bool:
        """Create A/B test between two model versions"""
        try:
            test_config = {
                'test_name': test_name,
                'model_a': model_a,
                'model_b': model_b,
                'traffic_split': traffic_split,
                'start_time': time.time(),
                'end_time': time.time() + duration_hours * 3600,
                'metrics': {'a': [], 'b': []}
            }

            self.active_tests[test_name] = test_config
            logger.info(f"Started A/B test {test_name}: {model_a} vs {model_b}")
            return True

        except Exception as e:
            logger.error(f"Failed to create A/B test: {e}")
            return False

    def select_model_for_request(self, test_name: str, request_id: str) -> str:
        """Select model version for specific request"""
        if test_name not in self.active_tests:
            return "default"

        test_config = self.active_tests[test_name]

        # Check if test is still active
        if time.time() > test_config['end_time']:
            return test_config['model_a']  # Default to A

        # Determine split based on request ID hash
        request_hash = hashlib.sha256(request_id.encode()).hexdigest()
        hash_value = int(request_hash[:8], 16) / (2**32)

        if hash_value < test_config['traffic_split']:
            return test_config['model_a']
        else:
            return test_config['model_b']

    def record_test_result(self, test_name: str, model_version: str,
                          success: bool, performance_metrics: Dict[str, float]) -> None:
        """Record test result for A/B test"""
        if test_name not in self.active_tests:
            return

        test_config = self.active_tests[test_name]
        variant = 'a' if model_version == test_config['model_a'] else 'b'

        result = {
            'timestamp': time.time(),
            'success': success,
            'metrics': performance_metrics
        }

        test_config['metrics'][variant].append(result)

    def analyze_test_results(self, test_name: str) -> Dict[str, Any]:
        """Analyze A/B test results"""
        if test_name not in self.active_tests:
            return {}

        test_config = self.active_tests[test_name]
        metrics_a = test_config['metrics']['a']
        metrics_b = test_config['metrics']['b']

        if not metrics_a or not metrics_b:
            return {'status': 'insufficient_data'}

        # Calculate success rates
        success_rate_a = np.mean([m['success'] for m in metrics_a])
        success_rate_b = np.mean([m['success'] for m in metrics_b])

        # Statistical significance test (simplified)
        n_a, n_b = len(metrics_a), len(metrics_b)
        p_pooled = (sum(m['success'] for m in metrics_a) + sum(m['success'] for m in metrics_b)) / (n_a + n_b)
        se = np.sqrt(p_pooled * (1 - p_pooled) * (1/n_a + 1/n_b))
        z_score = (success_rate_b - success_rate_a) / se if se > 0 else 0

        # Determine winner
        confidence = abs(z_score) > 1.96  # 95% confidence
        winner = 'b' if success_rate_b > success_rate_a else 'a'

        return {
            'status': 'completed',
            'winner': winner,
            'confidence': confidence,
            'success_rate_a': success_rate_a,
            'success_rate_b': success_rate_b,
            'sample_size_a': n_a,
            'sample_size_b': n_b,
            'z_score': z_score,
            'improvement': abs(success_rate_b - success_rate_a)
        }


# Example usage and demonstration
if __name__ == "__main__":
    # Configuration for continuous learning
    config = {
        'data_db_path': 'spacecraft_training_data.db',
        'models_directory': 'models',
        'batch_size': 128,
        'learning_rate': 1e-4,
        'update_frequency': 1800,  # 30 minutes for demo
        'min_samples_for_update': 100,
        'performance_threshold': 0.02
    }

    # Initialize continuous learning system
    continuous_learner = ContinuousLearner(config)

    try:
        # Start the system
        if continuous_learner.start():
            logger.info("Continuous learning system started successfully")

            # Simulate adding some mission data
            sample_data = []
            for i in range(50):
                sample = TrainingData(
                    sample_id=f"sample_{i}",
                    timestamp=time.time(),
                    spacecraft_id="SPACECRAFT_001",
                    mission_id="MISSION_001",
                    state_vector=np.random.randn(12).astype(np.float32),
                    action_vector=np.random.randn(6).astype(np.float32),
                    reward=np.random.random(),
                    next_state_vector=np.random.randn(12).astype(np.float32),
                    done=np.random.random() > 0.9,
                    success=np.random.random() > 0.3,
                    quality_score=DataQuality.GOOD
                )
                sample_data.append(sample)

            # Add mission data
            continuous_learner.add_mission_data(sample_data)

            # Run for a short time
            time.sleep(10)

            # Get data statistics
            stats = continuous_learner.data_collector.get_data_statistics()
            logger.info(f"Data statistics: {stats}")

            # List available models
            models = continuous_learner.model_manager.list_models()
            logger.info(f"Available models: {len(models)}")

        else:
            logger.error("Failed to start continuous learning system")

    except KeyboardInterrupt:
        logger.info("Shutting down...")

    finally:
        continuous_learner.stop()
