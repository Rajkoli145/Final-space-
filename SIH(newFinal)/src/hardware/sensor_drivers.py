"""
Real Sensor Integration Drivers for NEW PHASE 3

This module provides drivers for real spacecraft sensors including cameras,
lidar, IMU, GPS, star trackers, and other navigation sensors. It handles
real-time data acquisition, calibration, and integration with the Phase 2 AI system.

Key Features:
- Multi-sensor data acquisition with synchronization
- Real-time calibration and error correction
- Sensor fusion preprocessing
- Hardware-specific driver implementations
- Quality assessment and fault detection
- Thread-safe operations for real-time performance

Supported Sensors:
- Cameras (stereo, monocular, thermal)
- Lidar (3D point cloud scanners)
- IMU (accelerometer, gyroscope, magnetometer)
- GPS/GNSS receivers
- Star trackers for attitude determination
- Proximity sensors
- Force/torque sensors

Author: Spacecraft Docking AI Team
Phase: NEW PHASE 3 - Real-World Integration & Deployment
"""

import time
import threading
import logging
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import deque
import json
import struct
from pathlib import Path

# Import hardware interface from spacecraft_interface
from .spacecraft_interface import SensorData, SpacecraftSystemStatus, HardwareInterface

# Additional imports for specific sensor types
try:
    import pyrealsense2 as rs  # Intel RealSense cameras
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False

try:
    import serial  # Serial communication for IMU, GPS
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters"""
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    k1: float = 0.0  # Radial distortion coefficient
    k2: float = 0.0  # Radial distortion coefficient
    p1: float = 0.0  # Tangential distortion coefficient
    p2: float = 0.0  # Tangential distortion coefficient
    k3: float = 0.0  # Radial distortion coefficient


@dataclass
class IMUCalibration:
    """IMU calibration parameters"""
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    mag_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mag_scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    temperature_compensation: bool = True


class SensorDriver(ABC):
    """Abstract base class for sensor drivers"""

    def __init__(self, sensor_id: str, config: Dict[str, Any]):
        self.sensor_id = sensor_id
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.{sensor_id}")
        self.is_initialized = False
        self.is_running = False
        self.last_data_time = 0.0
        self.error_count = 0
        self.data_buffer = deque(maxlen=100)
        self.buffer_lock = threading.RLock()

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize sensor hardware"""
        pass

    @abstractmethod
    def read_data(self) -> Optional[SensorData]:
        """Read data from sensor"""
        pass

    @abstractmethod
    def get_sensor_info(self) -> Dict[str, Any]:
        """Get sensor information and capabilities"""
        pass

    @abstractmethod
    def calibrate(self) -> bool:
        """Perform sensor calibration"""
        pass

    @abstractmethod
    def shutdown(self):
        """Shutdown sensor"""
        pass

    def get_status(self) -> SpacecraftSystemStatus:
        """Get sensor status"""
        if not self.is_initialized:
            return SpacecraftSystemStatus.OFFLINE

        current_time = time.time()
        if current_time - self.last_data_time > self.config.get('timeout', 5.0):
            return SpacecraftSystemStatus.FAULT

        if self.error_count > self.config.get('max_errors', 10):
            return SpacecraftSystemStatus.DEGRADED

        return SpacecraftSystemStatus.NOMINAL

    def get_latest_data(self, n_samples: int = 1) -> List[SensorData]:
        """Get latest sensor data"""
        with self.buffer_lock:
            return list(self.data_buffer)[-n_samples:]


class CameraDriver(SensorDriver):
    """Camera sensor driver supporting various camera types"""

    def __init__(self, sensor_id: str, config: Dict[str, Any]):
        super().__init__(sensor_id, config)
        self.camera = None
        self.intrinsics = None
        self.capture_thread = None
        self.stop_event = threading.Event()

        # Camera-specific parameters
        self.camera_type = config.get('type', 'usb')  # usb, realsense, network
        self.resolution = config.get('resolution', (640, 480))
        self.fps = config.get('fps', 30)
        self.device_id = config.get('device_id', 0)

    def initialize(self) -> bool:
        """Initialize camera"""
        try:
            if self.camera_type == 'usb':
                self.camera = cv2.VideoCapture(self.device_id)
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                self.camera.set(cv2.CAP_PROP_FPS, self.fps)

            elif self.camera_type == 'realsense' and REALSENSE_AVAILABLE:
                self.camera = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.color,
                                   self.resolution[0], self.resolution[1],
                                   rs.format.bgr8, self.fps)
                config.enable_stream(rs.stream.depth,
                                   self.resolution[0], self.resolution[1],
                                   rs.format.z16, self.fps)
                self.camera.start(config)

            else:
                self.logger.error(f"Unsupported camera type: {self.camera_type}")
                return False

            # Load camera intrinsics if available
            self._load_camera_calibration()

            # Start capture thread
            self.capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
            self.capture_thread.start()

            self.is_initialized = True
            self.is_running = True
            self.logger.info(f"Camera {self.sensor_id} initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize camera: {e}")
            return False

    def _capture_worker(self):
        """Background thread for continuous image capture"""
        while not self.stop_event.is_set() and self.is_running:
            try:
                data = self.read_data()
                if data:
                    with self.buffer_lock:
                        self.data_buffer.append(data)

                time.sleep(1.0 / self.fps)

            except Exception as e:
                self.logger.error(f"Camera capture error: {e}")
                self.error_count += 1
                time.sleep(0.1)

    def read_data(self) -> Optional[SensorData]:
        """Read image data from camera"""
        if not self.is_initialized:
            return None

        try:
            current_time = time.time()

            if self.camera_type == 'usb':
                ret, frame = self.camera.read()
                if not ret:
                    self.error_count += 1
                    return None

                # Convert to standard format
                image_data = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            elif self.camera_type == 'realsense':
                frames = self.camera.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if not color_frame:
                    self.error_count += 1
                    return None

                # Convert to numpy arrays
                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data()) if depth_frame else None

                # Combine color and depth
                if depth_image is not None:
                    image_data = np.dstack([color_image, depth_image])
                else:
                    image_data = color_image
            else:
                return None

            # Apply calibration if available
            if self.intrinsics:
                image_data = self._undistort_image(image_data)

            self.last_data_time = current_time

            return SensorData(
                timestamp=current_time,
                sensor_type=f"camera_{self.sensor_id}",
                data=image_data,
                quality=self._assess_image_quality(image_data),
                status=self.get_status(),
                metadata={
                    'resolution': image_data.shape[:2],
                    'camera_type': self.camera_type,
                    'intrinsics': self.intrinsics.__dict__ if self.intrinsics else None
                }
            )

        except Exception as e:
            self.logger.error(f"Camera read error: {e}")
            self.error_count += 1
            return None

    def _load_camera_calibration(self):
        """Load camera calibration parameters"""
        calib_file = self.config.get('calibration_file')
        if calib_file and Path(calib_file).exists():
            try:
                with open(calib_file, 'r') as f:
                    calib_data = json.load(f)

                self.intrinsics = CameraIntrinsics(**calib_data)
                self.logger.info(f"Loaded camera calibration from {calib_file}")

            except Exception as e:
                self.logger.error(f"Failed to load camera calibration: {e}")

    def _undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Apply lens distortion correction"""
        if not self.intrinsics:
            return image

        try:
            # Camera matrix
            K = np.array([[self.intrinsics.fx, 0, self.intrinsics.cx],
                         [0, self.intrinsics.fy, self.intrinsics.cy],
                         [0, 0, 1]])

            # Distortion coefficients
            D = np.array([self.intrinsics.k1, self.intrinsics.k2,
                         self.intrinsics.p1, self.intrinsics.p2, self.intrinsics.k3])

            # Undistort image
            if len(image.shape) == 3 and image.shape[2] > 3:
                # Handle RGBD images - only undistort RGB channels
                rgb = image[:, :, :3]
                depth = image[:, :, 3:]
                rgb_undistorted = cv2.undistort(rgb, K, D)
                return np.dstack([rgb_undistorted, depth])
            else:
                return cv2.undistort(image, K, D)

        except Exception as e:
            self.logger.error(f"Image undistortion error: {e}")
            return image

    def _assess_image_quality(self, image: np.ndarray) -> float:
        """Assess image quality (0.0 to 1.0)"""
        try:
            # Use Laplacian variance as sharpness metric
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2GRAY)
            else:
                gray = image

            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Normalize to 0-1 range (empirically determined)
            quality = min(1.0, laplacian_var / 1000.0)
            return max(0.0, quality)

        except Exception:
            return 0.5  # Default moderate quality

    def get_sensor_info(self) -> Dict[str, Any]:
        """Get camera information"""
        return {
            'sensor_type': 'camera',
            'camera_type': self.camera_type,
            'resolution': self.resolution,
            'fps': self.fps,
            'has_calibration': self.intrinsics is not None,
            'capabilities': ['rgb', 'depth'] if self.camera_type == 'realsense' else ['rgb']
        }

    def calibrate(self) -> bool:
        """Perform camera calibration (placeholder)"""
        # This would implement camera calibration using checkerboard patterns
        self.logger.info("Camera calibration not implemented - using existing calibration")
        return True

    def shutdown(self):
        """Shutdown camera"""
        self.is_running = False
        self.stop_event.set()

        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)

        if self.camera:
            if self.camera_type == 'usb':
                self.camera.release()
            elif self.camera_type == 'realsense':
                self.camera.stop()

        self.logger.info(f"Camera {self.sensor_id} shutdown complete")


class IMUDriver(SensorDriver):
    """IMU (Inertial Measurement Unit) sensor driver"""

    def __init__(self, sensor_id: str, config: Dict[str, Any]):
        super().__init__(sensor_id, config)
        self.serial_conn = None
        self.calibration = IMUCalibration()
        self.data_thread = None
        self.stop_event = threading.Event()

        # IMU-specific parameters
        self.port = config.get('port', '/dev/ttyUSB0')
        self.baudrate = config.get('baudrate', 115200)
        self.sample_rate = config.get('sample_rate', 100)  # Hz

    def initialize(self) -> bool:
        """Initialize IMU"""
        if not SERIAL_AVAILABLE:
            self.logger.error("Serial communication not available")
            return False

        try:
            import serial
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1.0,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS
            )

            # Load calibration if available
            self._load_imu_calibration()

            # Start data acquisition thread
            self.data_thread = threading.Thread(target=self._data_worker, daemon=True)
            self.data_thread.start()

            self.is_initialized = True
            self.is_running = True
            self.logger.info(f"IMU {self.sensor_id} initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize IMU: {e}")
            return False

    def _data_worker(self):
        """Background thread for continuous IMU data acquisition"""
        while not self.stop_event.is_set() and self.is_running:
            try:
                data = self.read_data()
                if data:
                    with self.buffer_lock:
                        self.data_buffer.append(data)

                time.sleep(1.0 / self.sample_rate)

            except Exception as e:
                self.logger.error(f"IMU data acquisition error: {e}")
                self.error_count += 1
                time.sleep(0.1)

    def read_data(self) -> Optional[SensorData]:
        """Read IMU data"""
        if not self.is_initialized or not self.serial_conn:
            return None

        try:
            # Read data from serial port
            line = self.serial_conn.readline().decode('utf-8').strip()
            if not line:
                return None

            # Parse IMU data (format: ax,ay,az,gx,gy,gz,mx,my,mz,temp)
            values = [float(x) for x in line.split(',')]
            if len(values) < 9:
                self.error_count += 1
                return None

            current_time = time.time()

            # Extract raw measurements
            accel_raw = np.array(values[0:3])  # m/s²
            gyro_raw = np.array(values[3:6])   # rad/s
            mag_raw = np.array(values[6:9])    # µT
            temperature = values[9] if len(values) > 9 else 0.0  # °C

            # Apply calibration
            accel_cal = self._calibrate_accelerometer(accel_raw, temperature)
            gyro_cal = self._calibrate_gyroscope(gyro_raw, temperature)
            mag_cal = self._calibrate_magnetometer(mag_raw, temperature)

            # Combine calibrated data
            imu_data = np.concatenate([accel_cal, gyro_cal, mag_cal, [temperature]])

            self.last_data_time = current_time

            return SensorData(
                timestamp=current_time,
                sensor_type=f"imu_{self.sensor_id}",
                data=imu_data,
                quality=self._assess_imu_quality(accel_cal, gyro_cal, mag_cal),
                status=self.get_status(),
                metadata={
                    'sample_rate': self.sample_rate,
                    'temperature': temperature,
                    'calibrated': True,
                    'data_format': 'ax,ay,az,gx,gy,gz,mx,my,mz,temp'
                }
            )

        except Exception as e:
            self.logger.error(f"IMU read error: {e}")
            self.error_count += 1
            return None

    def _load_imu_calibration(self):
        """Load IMU calibration parameters"""
        calib_file = self.config.get('calibration_file')
        if calib_file and Path(calib_file).exists():
            try:
                with open(calib_file, 'r') as f:
                    calib_data = json.load(f)

                # Load calibration parameters
                if 'accel_bias' in calib_data:
                    self.calibration.accel_bias = np.array(calib_data['accel_bias'])
                if 'accel_scale' in calib_data:
                    self.calibration.accel_scale = np.array(calib_data['accel_scale'])
                if 'gyro_bias' in calib_data:
                    self.calibration.gyro_bias = np.array(calib_data['gyro_bias'])
                if 'gyro_scale' in calib_data:
                    self.calibration.gyro_scale = np.array(calib_data['gyro_scale'])
                if 'mag_bias' in calib_data:
                    self.calibration.mag_bias = np.array(calib_data['mag_bias'])
                if 'mag_scale' in calib_data:
                    self.calibration.mag_scale = np.array(calib_data['mag_scale'])

                self.logger.info(f"Loaded IMU calibration from {calib_file}")

            except Exception as e:
                self.logger.error(f"Failed to load IMU calibration: {e}")

    def _calibrate_accelerometer(self, accel_raw: np.ndarray, temperature: float) -> np.ndarray:
        """Apply accelerometer calibration"""
        # Remove bias and apply scale factors
        accel_cal = (accel_raw - self.calibration.accel_bias) * self.calibration.accel_scale

        # Temperature compensation (if enabled)
        if self.calibration.temperature_compensation:
            temp_coeff = 0.001  # Typical temperature coefficient
            temp_offset = temperature - 25.0  # Reference temperature
            accel_cal *= (1.0 + temp_coeff * temp_offset)

        return accel_cal

    def _calibrate_gyroscope(self, gyro_raw: np.ndarray, temperature: float) -> np.ndarray:
        """Apply gyroscope calibration"""
        # Remove bias and apply scale factors
        gyro_cal = (gyro_raw - self.calibration.gyro_bias) * self.calibration.gyro_scale

        # Temperature compensation
        if self.calibration.temperature_compensation:
            temp_coeff = 0.002  # Gyro is more temperature sensitive
            temp_offset = temperature - 25.0
            gyro_cal *= (1.0 + temp_coeff * temp_offset)

        return gyro_cal

    def _calibrate_magnetometer(self, mag_raw: np.ndarray, temperature: float) -> np.ndarray:
        """Apply magnetometer calibration"""
        # Remove bias and apply scale factors (hard/soft iron correction)
        mag_cal = (mag_raw - self.calibration.mag_bias) * self.calibration.mag_scale
        return mag_cal

    def _assess_imu_quality(self, accel: np.ndarray, gyro: np.ndarray, mag: np.ndarray) -> float:
        """Assess IMU data quality"""
        try:
            # Check for reasonable value ranges
            accel_ok = np.all(np.abs(accel) < 50.0)  # m/s²
            gyro_ok = np.all(np.abs(gyro) < 10.0)    # rad/s
            mag_ok = np.all(np.abs(mag) < 100.0)     # µT

            # Check for NaN or infinite values
            values_ok = np.all(np.isfinite(accel)) and np.all(np.isfinite(gyro)) and np.all(np.isfinite(mag))

            if accel_ok and gyro_ok and mag_ok and values_ok:
                return 1.0
            elif values_ok:
                return 0.5
            else:
                return 0.0

        except Exception:
            return 0.0

    def get_sensor_info(self) -> Dict[str, Any]:
        """Get IMU information"""
        return {
            'sensor_type': 'imu',
            'sample_rate': self.sample_rate,
            'port': self.port,
            'capabilities': ['accelerometer', 'gyroscope', 'magnetometer', 'temperature'],
            'calibrated': True
        }

    def calibrate(self) -> bool:
        """Perform IMU calibration"""
        # This would implement IMU calibration procedures
        self.logger.info("IMU calibration not implemented - using existing calibration")
        return True

    def shutdown(self):
        """Shutdown IMU"""
        self.is_running = False
        self.stop_event.set()

        if self.data_thread and self.data_thread.is_alive():
            self.data_thread.join(timeout=2.0)

        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()

        self.logger.info(f"IMU {self.sensor_id} shutdown complete")


class LidarDriver(SensorDriver):
    """Lidar sensor driver for 3D point cloud data"""

    def __init__(self, sensor_id: str, config: Dict[str, Any]):
        super().__init__(sensor_id, config)
        self.lidar_interface = None
        self.scan_thread = None
        self.stop_event = threading.Event()

        # Lidar-specific parameters
        self.interface_type = config.get('interface', 'serial')  # serial, ethernet
        self.scan_rate = config.get('scan_rate', 10)  # Hz
        self.range_max = config.get('range_max', 100.0)  # meters
        self.angular_resolution = config.get('angular_resolution', 0.25)  # degrees

    def initialize(self) -> bool:
        """Initialize Lidar"""
        try:
            # Initialize hardware interface based on type
            if self.interface_type == 'serial':
                from .spacecraft_interface import SerialInterface
                self.lidar_interface = SerialInterface(
                    port=self.config.get('port', '/dev/ttyUSB2'),
                    baudrate=self.config.get('baudrate', 230400)
                )
            elif self.interface_type == 'ethernet':
                from .spacecraft_interface import EthernetInterface
                self.lidar_interface = EthernetInterface(
                    host=self.config.get('host', '192.168.1.201'),
                    port=self.config.get('port', 2368)
                )
            else:
                self.logger.error(f"Unsupported lidar interface: {self.interface_type}")
                return False

            if not self.lidar_interface.initialize():
                return False

            # Start scanning thread
            self.scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
            self.scan_thread.start()

            self.is_initialized = True
            self.is_running = True
            self.logger.info(f"Lidar {self.sensor_id} initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize Lidar: {e}")
            return False

    def _scan_worker(self):
        """Background thread for continuous lidar scanning"""
        while not self.stop_event.is_set() and self.is_running:
            try:
                data = self.read_data()
                if data:
                    with self.buffer_lock:
                        self.data_buffer.append(data)

                time.sleep(1.0 / self.scan_rate)

            except Exception as e:
                self.logger.error(f"Lidar scan error: {e}")
                self.error_count += 1
                time.sleep(0.1)

    def read_data(self) -> Optional[SensorData]:
        """Read lidar point cloud data"""
        if not self.is_initialized or not self.lidar_interface:
            return None

        try:
            # Read raw data from lidar
            raw_data = self.lidar_interface.read_data()
            if not raw_data:
                return None

            current_time = time.time()

            # Parse lidar data into point cloud
            point_cloud = self._parse_lidar_data(raw_data)
            if point_cloud is None or len(point_cloud) == 0:
                self.error_count += 1
                return None

            # Filter and process point cloud
            processed_cloud = self._process_point_cloud(point_cloud)

            self.last_data_time = current_time

            return SensorData(
                timestamp=current_time,
                sensor_type=f"lidar_{self.sensor_id}",
                data=processed_cloud,
                quality=self._assess_lidar_quality(processed_cloud),
                status=self.get_status(),
                metadata={
                    'num_points': len(processed_cloud),
                    'range_max': self.range_max,
                    'angular_resolution': self.angular_resolution,
                    'scan_rate': self.scan_rate
                }
            )

        except Exception as e:
            self.logger.error(f"Lidar read error: {e}")
            self.error_count += 1
            return None

    def _parse_lidar_data(self, raw_data: bytes) -> Optional[np.ndarray]:
        """Parse raw lidar data into point cloud format"""
        try:
            # This is a simplified parser for generic lidar data
            # Real implementation would depend on specific lidar protocol

            if len(raw_data) < 12:  # Minimum data size
                return None

            # Assume data format: [angle, distance, intensity] repeated
            num_points = len(raw_data) // 12  # 4 bytes each for angle, distance, intensity

            points = []
            for i in range(num_points):
                offset = i * 12
                angle = struct.unpack('f', raw_data[offset:offset+4])[0]
                distance = struct.unpack('f', raw_data[offset+4:offset+8])[0]
                intensity = struct.unpack('f', raw_data[offset+8:offset+12])[0]

                # Convert polar to Cartesian coordinates
                if 0 < distance <= self.range_max:
                    x = distance * np.cos(np.radians(angle))
                    y = distance * np.sin(np.radians(angle))
                    z = 0.0  # 2D lidar, extend for 3D

                    points.append([x, y, z, intensity])

            return np.array(points) if points else None

        except Exception as e:
            self.logger.error(f"Lidar data parsing error: {e}")
            return None

    def _process_point_cloud(self, point_cloud: np.ndarray) -> np.ndarray:
        """Process and filter point cloud data"""
        if len(point_cloud) == 0:
            return point_cloud

        # Remove invalid points
        valid_mask = (
            (point_cloud[:, 3] > 0) &  # Positive intensity
            (np.linalg.norm(point_cloud[:, :3], axis=1) <= self.range_max)  # Within range
        )
        filtered_cloud = point_cloud[valid_mask]

        # Additional filtering could include:
        # - Statistical outlier removal
        # - Voxel grid downsampling
        # - Ground plane removal

        return filtered_cloud

    def _assess_lidar_quality(self, point_cloud: np.ndarray) -> float:
        """Assess lidar data quality"""
        try:
            if len(point_cloud) == 0:
                return 0.0

            # Quality based on point density and distribution
            num_points = len(point_cloud)
            expected_points = 360 / self.angular_resolution  # Full rotation

            density_quality = min(1.0, num_points / expected_points)

            # Check intensity distribution
            intensities = point_cloud[:, 3]
            intensity_quality = 1.0 if np.std(intensities) > 0 else 0.5

            return (density_quality + intensity_quality) / 2.0

        except Exception:
            return 0.0

    def get_sensor_info(self) -> Dict[str, Any]:
        """Get lidar information"""
        return {
            'sensor_type':
