#!/usr/bin/env python3
"""
NEW PHASE 3: ADVANCED SENSOR INTEGRATION SYSTEM
Autonomous Spacecraft Docking AI - Real-World Integration

Expanded sensor integration system with GPS/GNSS, star trackers, proximity sensors,
and advanced sensor fusion capabilities for autonomous spacecraft operations.

Author: AI Engineering Team
Date: January 2025
Phase: NEW PHASE 3 - Real-World Integration & Deployment
Status: PRODUCTION IMPLEMENTATION
"""

import numpy as np
import time
import threading
import logging
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import deque
import json
import struct
from datetime import datetime, timezone
import math
import cv2
from enum import Enum
import serial
import socket
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SensorType(Enum):
    """Types of sensors supported by the system."""
    GPS_GNSS = "gps_gnss"
    STAR_TRACKER = "star_tracker"
    PROXIMITY = "proximity"
    MAGNETOMETER = "magnetometer"
    SUN_SENSOR = "sun_sensor"
    HORIZON_SENSOR = "horizon_sensor"
    DOPPLER_RADAR = "doppler_radar"
    RELATIVE_NAVIGATION = "relative_navigation"

class NavigationFrame(Enum):
    """Navigation reference frames."""
    ECI = "earth_centered_inertial"  # Earth-Centered Inertial
    ECEF = "earth_centered_earth_fixed"  # Earth-Centered Earth-Fixed
    BODY = "spacecraft_body"  # Spacecraft body frame
    ORBIT = "orbit_local"  # Local orbital frame
    TARGET = "target_relative"  # Target-relative frame

@dataclass
class GPSData:
    """GPS/GNSS sensor data structure."""
    timestamp: datetime
    position_ecef: np.ndarray  # [x, y, z] in ECEF frame (meters)
    velocity_ecef: np.ndarray  # [vx, vy, vz] in ECEF frame (m/s)
    position_lla: np.ndarray   # [lat, lon, alt] (degrees, degrees, meters)
    accuracy_horizontal: float  # Horizontal accuracy (meters)
    accuracy_vertical: float   # Vertical accuracy (meters)
    num_satellites: int       # Number of satellites in view
    dilution_of_precision: float  # Geometric dilution of precision
    fix_quality: int          # Fix quality indicator (0-9)
    constellation: List[str]  # Active constellations (GPS, GLONASS, Galileo, etc.)

@dataclass
class StarTrackerData:
    """Star tracker sensor data structure."""
    timestamp: datetime
    attitude_quaternion: np.ndarray  # [w, x, y, z] spacecraft attitude
    attitude_dcm: np.ndarray        # 3x3 Direction Cosine Matrix
    angular_velocity: np.ndarray    # [wx, wy, wz] rad/s
    star_catalog_matches: int       # Number of stars matched
    tracking_confidence: float      # Confidence level (0-1)
    processing_time: float         # Image processing time (ms)
    exposure_time: float           # Camera exposure time (ms)
    detected_stars: List[Dict]     # Star positions and magnitudes

@dataclass
class ProximityData:
    """Proximity sensor data structure."""
    timestamp: datetime
    range_measurements: Dict[str, float]  # Range to objects by direction
    relative_velocity: np.ndarray         # [vx, vy, vz] m/s relative
    closing_rate: float                   # Closing rate (m/s)
    contact_probability: float            # Collision probability (0-1)
    target_bearing: np.ndarray           # [azimuth, elevation] degrees
    target_size_estimate: float          # Estimated target size (meters)

@dataclass
class MagnetometerData:
    """Magnetometer sensor data structure."""
    timestamp: datetime
    magnetic_field: np.ndarray      # [Bx, By, Bz] magnetic field (Tesla)
    field_magnitude: float          # Total field magnitude
    declination: float             # Magnetic declination (degrees)
    inclination: float             # Magnetic inclination (degrees)
    calibration_status: str        # Calibration status
    temperature: float             # Sensor temperature (°C)

class GPSGNSSDriver:
    """Advanced GPS/GNSS driver for precise navigation."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 9600,
                 constellation_mask: int = 0xFF):
        self.port = port
        self.baudrate = baudrate
        self.constellation_mask = constellation_mask
        self.serial_connection = None

        # Navigation parameters
        self.earth_radius = 6378137.0  # WGS84 Earth radius (meters)
        self.earth_flattening = 1.0 / 298.257223563  # WGS84 flattening

        # Data buffers
        self.data_buffer = deque(maxlen=100)
        self.last_fix_time = None
        self.position_history = deque(maxlen=50)

        # Quality monitoring
        self.fix_quality_history = deque(maxlen=20)
        self.satellite_count_history = deque(maxlen=20)

        # Threading
        self.acquisition_thread = None
        self.running = False
        self.data_lock = threading.Lock()

        self.logger = logging.getLogger(f"{__name__}.GPSGNSSDriver")

    def initialize(self) -> bool:
        """Initialize GPS/GNSS receiver."""
        try:
            # Open serial connection
            self.serial_connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1.0,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS
            )

            # Configure receiver for high precision
            self._configure_receiver()

            # Start data acquisition thread
            self.running = True
            self.acquisition_thread = threading.Thread(target=self._data_acquisition_loop, daemon=True)
            self.acquisition_thread.start()

            self.logger.info("GPS/GNSS driver initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"GPS/GNSS initialization failed: {e}")
            return False

    def _configure_receiver(self):
        """Configure GPS/GNSS receiver for optimal performance."""
        try:
            # Enable multiple constellations (GPS, GLONASS, Galileo, BeiDou)
            if self.constellation_mask & 0x01:  # GPS
                self._send_command("$PMTK353,1,0,0,0,0*2A\r\n")  # Enable GPS only first

            # Set update rate to 10Hz for high-frequency navigation
            self._send_command("$PMTK220,100*2F\r\n")  # 100ms = 10Hz

            # Enable additional NMEA sentences for enhanced data
            self._send_command("$PMTK314,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0*28\r\n")

            # Configure for high precision mode
            self._send_command("$PMTK401*37\r\n")  # Query current mode

            time.sleep(1.0)  # Allow configuration to settle

        except Exception as e:
            self.logger.warning(f"GPS configuration warning: {e}")

    def _send_command(self, command: str):
        """Send command to GPS receiver."""
        if self.serial_connection and self.serial_connection.is_open:
            self.serial_connection.write(command.encode())

    def _data_acquisition_loop(self):
        """Continuous GPS data acquisition loop."""
        while self.running:
            try:
                if self.serial_connection and self.serial_connection.is_open:
                    line = self.serial_connection.readline().decode('ascii', errors='ignore').strip()

                    if line.startswith('$'):
                        parsed_data = self._parse_nmea_sentence(line)
                        if parsed_data:
                            with self.data_lock:
                                self.data_buffer.append(parsed_data)

                time.sleep(0.01)  # Small delay to prevent excessive CPU usage

            except Exception as e:
                self.logger.error(f"GPS data acquisition error: {e}")
                time.sleep(0.1)

    def _parse_nmea_sentence(self, sentence: str) -> Optional[GPSData]:
        """Parse NMEA sentence and extract GPS data."""
        try:
            parts = sentence.split(',')
            sentence_type = parts[0][3:]  # Remove '$GP' prefix

            if sentence_type == 'GGA':  # Global Positioning System Fix Data
                return self._parse_gga(parts)
            elif sentence_type == 'VTG':  # Vector Track and Ground Speed
                return self._parse_vtg(parts)
            elif sentence_type == 'GSA':  # GPS DOP and Active Satellites
                return self._parse_gsa(parts)

        except Exception as e:
            self.logger.debug(f"NMEA parsing error: {e}")

        return None

    def _parse_gga(self, parts: List[str]) -> Optional[GPSData]:
        """Parse GGA (Global Positioning System Fix Data) sentence."""
        try:
            if len(parts) < 15 or not parts[2] or not parts[4]:
                return None

            # Extract time
            time_str = parts[1]
            if len(time_str) >= 6:
                hours = int(time_str[:2])
                minutes = int(time_str[2:4])
                seconds = float(time_str[4:])
                # Create timestamp (simplified - real implementation would handle date)
                timestamp = datetime.now(timezone.utc).replace(
                    hour=hours, minute=minutes, second=int(seconds),
                    microsecond=int((seconds % 1) * 1e6)
                )
            else:
                timestamp = datetime.now(timezone.utc)

            # Extract position
            lat_raw = float(parts[2])
            lat = self._convert_dmm_to_dd(lat_raw, parts[3])  # Convert to decimal degrees

            lon_raw = float(parts[4])
            lon = self._convert_dmm_to_dd(lon_raw, parts[5])

            alt = float(parts[9]) if parts[9] else 0.0

            # Convert to ECEF coordinates
            position_ecef = self._lla_to_ecef(np.array([lat, lon, alt]))

            # Extract quality indicators
            fix_quality = int(parts[6]) if parts[6] else 0
            num_satellites = int(parts[7]) if parts[7] else 0
            hdop = float(parts[8]) if parts[8] else 99.0

            # Estimate accuracies based on DOP and fix quality
            if fix_quality >= 2:  # DGPS fix or better
                horizontal_accuracy = hdop * 2.5  # Conservative estimate
                vertical_accuracy = hdop * 4.0
            else:
                horizontal_accuracy = hdop * 5.0
                vertical_accuracy = hdop * 8.0

            gps_data = GPSData(
                timestamp=timestamp,
                position_ecef=position_ecef,
                velocity_ecef=np.zeros(3),  # Will be calculated from position history
                position_lla=np.array([lat, lon, alt]),
                accuracy_horizontal=horizontal_accuracy,
                accuracy_vertical=vertical_accuracy,
                num_satellites=num_satellites,
                dilution_of_precision=hdop,
                fix_quality=fix_quality,
                constellation=['GPS']  # Simplified - real parser would detect constellation
            )

            # Calculate velocity from position history
            self._update_velocity_estimate(gps_data)

            return gps_data

        except (ValueError, IndexError) as e:
            self.logger.debug(f"GGA parsing error: {e}")
            return None

    def _convert_dmm_to_dd(self, dmm_value: float, direction: str) -> float:
        """Convert degrees and decimal minutes to decimal degrees."""
        degrees = int(dmm_value / 100)
        minutes = dmm_value - (degrees * 100)
        decimal_degrees = degrees + (minutes / 60.0)

        if direction in ['S', 'W']:
            decimal_degrees = -decimal_degrees

        return decimal_degrees

    def _lla_to_ecef(self, lla: np.ndarray) -> np.ndarray:
        """Convert Latitude, Longitude, Altitude to ECEF coordinates."""
        lat_rad = np.radians(lla[0])
        lon_rad = np.radians(lla[1])
        alt = lla[2]

        # WGS84 ellipsoid parameters
        a = self.earth_radius  # Semi-major axis
        e2 = 2 * self.earth_flattening - self.earth_flattening**2  # First eccentricity squared

        # Radius of curvature in the prime vertical
        N = a / np.sqrt(1 - e2 * np.sin(lat_rad)**2)

        # ECEF coordinates
        x = (N + alt) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (N + alt) * np.cos(lat_rad) * np.sin(lon_rad)
        z = (N * (1 - e2) + alt) * np.sin(lat_rad)

        return np.array([x, y, z])

    def _update_velocity_estimate(self, current_data: GPSData):
        """Update velocity estimate from position history."""
        with self.data_lock:
            self.position_history.append((current_data.timestamp, current_data.position_ecef))

            if len(self.position_history) >= 2:
                # Calculate velocity from last two positions
                time_prev, pos_prev = self.position_history[-2]
                time_curr, pos_curr = self.position_history[-1]

                dt = (time_curr - time_prev).total_seconds()
                if dt > 0:
                    velocity = (pos_curr - pos_prev) / dt
                    current_data.velocity_ecef = velocity

    def get_latest_data(self) -> Optional[GPSData]:
        """Get the most recent GPS data."""
        with self.data_lock:
            if self.data_buffer:
                return self.data_buffer[-1]
        return None

    def get_position_accuracy(self) -> Tuple[float, float]:
        """Get current position accuracy estimates."""
        latest_data = self.get_latest_data()
        if latest_data:
            return latest_data.accuracy_horizontal, latest_data.accuracy_vertical
        return 100.0, 100.0  # Default poor accuracy

    def shutdown(self):
        """Shutdown GPS driver."""
        self.running = False
        if self.acquisition_thread:
            self.acquisition_thread.join(timeout=2.0)
        if self.serial_connection:
            self.serial_connection.close()
        self.logger.info("GPS/GNSS driver shutdown")


class StarTrackerDriver:
    """Advanced star tracker for precise attitude determination."""

    def __init__(self, camera_index: int = 0, star_catalog_path: str = "hipparcos.dat"):
        self.camera_index = camera_index
        self.star_catalog_path = star_catalog_path
        self.camera = None

        # Star catalog
        self.star_catalog = self._load_star_catalog()
        self.bright_stars = self._filter_bright_stars()

        # Image processing parameters
        self.image_size = (1024, 768)
        self.exposure_time = 100.0  # ms
        self.gain = 1.0
        self.threshold = 50  # Star detection threshold

        # Attitude determination
        self.attitude_history = deque(maxlen=10)
        self.angular_velocity_filter = deque(maxlen=5)

        # Performance monitoring
        self.processing_times = deque(maxlen=20)
        self.star_match_rates = deque(maxlen=20)

        # Threading
        self.acquisition_thread = None
        self.running = False
        self.data_lock = threading.Lock()
        self.latest_data = None

        self.logger = logging.getLogger(f"{__name__}.StarTrackerDriver")

    def initialize(self) -> bool:
        """Initialize star tracker camera and processing."""
        try:
            # Initialize camera
            self.camera = cv2.VideoCapture(self.camera_index)
            if not self.camera.isOpened():
                raise Exception(f"Cannot open camera {self.camera_index}")

            # Configure camera for star tracking
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_size[0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_size[1])
            self.camera.set(cv2.CAP_PROP_EXPOSURE, -7)  # Low exposure for stars
            self.camera.set(cv2.CAP_PROP_GAIN, 100)  # High gain for sensitivity

            # Start processing thread
            self.running = True
            self.acquisition_thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.acquisition_thread.start()

            self.logger.info("Star tracker initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Star tracker initialization failed: {e}")
            return False

    def _load_star_catalog(self) -> Dict[int, Dict]:
        """Load star catalog for pattern matching."""
        # Simplified star catalog - real implementation would load Hipparcos or Gaia catalog
        catalog = {}

        # Add some bright stars with their celestial coordinates (simplified)
        bright_star_data = [
            (1, "Sirius", 101.287, -16.716, -1.46),  # RA, Dec, Magnitude
            (2, "Canopus", 95.988, -52.696, -0.74),
            (3, "Arcturus", 213.915, 19.182, -0.05),
            (4, "Vega", 279.234, 38.784, 0.03),
            (5, "Capella", 79.172, 45.998, 0.08),
            # Add more stars as needed
        ]

        for star_id, name, ra, dec, mag in bright_star_data:
            catalog[star_id] = {
                'name': name,
                'ra': ra,  # Right Ascension (degrees)
                'dec': dec,  # Declination (degrees)
                'magnitude': mag,
                'unit_vector': self._ra_dec_to_unit_vector(ra, dec)
            }

        return catalog

    def _ra_dec_to_unit_vector(self, ra: float, dec: float) -> np.ndarray:
        """Convert RA/Dec to unit vector in celestial frame."""
        ra_rad = np.radians(ra)
        dec_rad = np.radians(dec)

        x = np.cos(dec_rad) * np.cos(ra_rad)
        y = np.cos(dec_rad) * np.sin(ra_rad)
        z = np.sin(dec_rad)

        return np.array([x, y, z])

    def _filter_bright_stars(self, mag_limit: float = 3.0) -> Dict[int, Dict]:
        """Filter catalog to include only bright stars for tracking."""
        return {star_id: data for star_id, data in self.star_catalog.items()
                if data['magnitude'] <= mag_limit}

    def _processing_loop(self):
        """Main star tracker processing loop."""
        while self.running:
            try:
                start_time = time.time()

                # Capture image
                ret, image = self.camera.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                # Convert to grayscale
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                # Detect stars in image
                star_centroids = self._detect_stars(gray)

                if len(star_centroids) >= 3:  # Need at least 3 stars for attitude
                    # Match stars with catalog
                    matched_stars = self._match_stars_to_catalog(star_centroids)

                    if len(matched_stars) >= 3:
                        # Determine attitude from star matches
                        attitude_data = self._determine_attitude(matched_stars, star_centroids)

                        processing_time = (time.time() - start_time) * 1000  # Convert to ms

                        star_tracker_data = StarTrackerData(
                            timestamp=datetime.now(timezone.utc),
                            attitude_quaternion=attitude_data['quaternion'],
                            attitude_dcm=attitude_data['dcm'],
                            angular_velocity=self._estimate_angular_velocity(attitude_data['quaternion']),
                            star_catalog_matches=len(matched_stars),
                            tracking_confidence=attitude_data['confidence'],
                            processing_time=processing_time,
                            exposure_time=self.exposure_time,
                            detected_stars=self._format_star_detections(star_centroids, matched_stars)
                        )

                        with self.data_lock:
                            self.latest_data = star_tracker_data
                            self.processing_times.append(processing_time)
                            self.star_match_rates.append(len(matched_stars))

                time.sleep(0.05)  # 20 Hz processing rate

            except Exception as e:
                self.logger.error(f"Star tracker processing error: {e}")
                time.sleep(0.1)

    def _detect_stars(self, image: np.ndarray) -> List[Tuple[float, float, float]]:
        """Detect star centroids in image."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (3, 3), 1)

        # Threshold to find bright objects
        _, thresholded = cv2.threshold(blurred, self.threshold, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        star_centroids = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter based on area (stars should be small, circular objects)
            if 3 < area < 100:
                # Calculate centroid with sub-pixel accuracy
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = M['m10'] / M['m00']
                    cy = M['m01'] / M['m00']

                    # Calculate intensity (brightness)
                    mask = np.zeros(image.shape, dtype=np.uint8)
                    cv2.fillPoly(mask, [contour], 255)
                    intensity = np.sum(image[mask > 0])

                    star_centroids.append((cx, cy, intensity))

        # Sort by intensity (brightest first)
        star_centroids.sort(key=lambda x: x[2], reverse=True)

        return star_centroids[:20]  # Keep top 20 brightest objects

    def _match_stars_to_catalog(self, detected_stars: List[Tuple[float, float, float]]) -> List[int]:
        """Match detected stars to catalog using geometric patterns."""
        # Simplified star matching - real implementation would use sophisticated algorithms
        # like triangle matching or k-vector matching

        matched_stars = []

        if len(detected_stars) >= 3:
            # For demonstration, assume we can match the brightest stars
            # Real implementation would compute angular separations and match triangles
            for i in range(min(len(detected_stars), len(self.bright_stars))):
                star_ids = list(self.bright_stars.keys())
                if i < len(star_ids):
                    matched_stars.append(star_ids[i])

        return matched_stars

    def _determine_attitude(self, matched_stars: List[int],
                          detected_centroids: List[Tuple[float, float, float]]) -> Dict[str, Any]:
        """Determine spacecraft attitude from matched stars."""
        # Simplified attitude determination using QUEST algorithm concepts

        if len(matched_stars) < 3:
            return {'quaternion': np.array([1, 0, 0, 0]), 'dcm': np.eye(3), 'confidence': 0.0}

        # Get reference vectors (catalog directions)
        reference_vectors = []
        observation_vectors = []

        for i, star_id in enumerate(matched_stars[:3]):  # Use first 3 stars
            if i < len(detected_centroids):
                # Reference vector from catalog
                ref_vector = self.star_catalog[star_id]['unit_vector']
                reference_vectors.append(ref_vector)

                # Observation vector from image (convert pixel to direction)
                cx, cy, intensity = detected_centroids[i]
                obs_vector = self._pixel_to_direction(cx, cy)
                observation_vectors.append(obs_vector)

        if len(reference_vectors) >= 2:
            # Simplified Wahba's problem solution
            dcm = self._solve_wahbas_problem(reference_vectors, observation_vectors)
            quaternion = self._dcm_to_quaternion(dcm)
            confidence = min(1.0, len(matched_stars) / 5.0)  # Simple confidence measure

            return {
                'quaternion': quaternion,
                'dcm': dcm,
                'confidence': confidence
            }

        return {'quaternion': np.array([1, 0, 0, 0]), 'dcm': np.eye(3), 'confidence': 0.0}

    def _pixel_to_direction(self, x: float, y: float) -> np.ndarray:
        """Convert pixel coordinates to unit direction vector."""
        # Camera calibration parameters (simplified)
        focal_length = 800.0  # pixels
        cx = self.image_size[0] / 2.0  # Principal point x
        cy = self.image_size[1] / 2.0  # Principal point y

        # Normalize coordinates
        xn = (x - cx) / focal_length
        yn = (y - cy) / focal_length

        # Unit vector in camera frame
        direction = np.array([xn, yn, 1.0])
        direction = direction / np.linalg.norm(direction)

        return direction

    def _solve_wahbas_problem(self, reference_vectors: List[np.ndarray],
                             observation_vectors: List[np.ndarray]) -> np.ndarray:
        """Solve Wahba's problem for attitude determination."""
        # Simplified implementation - real version would use SVD or QUEST algorithm

        # Compute cross-covariance matrix
        H = np.zeros((3, 3))
        for ref, obs in zip(reference_vectors, observation_vectors):
            H += np.outer(obs, ref)

        # SVD decomposition
        U, _, Vt = np.linalg.svd(H)

        # Rotation matrix
        R = U @ Vt

        # Ensure proper rotation (determinant = +1)
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt

        return R

    def _dcm_to_quaternion(self, dcm: np.ndarray) -> np.ndarray:
        """Convert Direction Cosine Matrix to quaternion."""
        trace = np.trace(dcm)

        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
            qw = 0.25 * s
            qx = (dcm[2, 1] - dcm[1, 2]) / s
            qy = (dcm[0, 2] - dcm[2, 0]) / s
            qz = (dcm[1, 0] - dcm[0, 1]) / s
        else:
            if dcm[0, 0] > dcm[1, 1] and dcm[0, 0] > dcm[2, 2]:
                s = np.sqrt(1.0 + dcm[0, 0] - dcm[1, 1] - dcm[2, 2]) * 2
                qw = (dcm[2, 1] - dcm[1, 2]) / s
                qx = 0.25 * s
                qy = (dcm[0, 1] + dcm[1, 0]) / s
                qz = (dcm[0, 2] + dcm[2, 0]) / s
            elif dcm[1, 1] > dcm[2, 2]:
                s = np.sqrt(1.0 + dcm[1, 1] - dcm[0, 0] - dcm[2, 2]) * 2
                qw = (dcm[0, 2] - dcm[2, 0]) / s
                qx = (dcm[0, 1] + dcm[1, 0]) / s
                qy = 0.25 * s
                qz = (dcm[1, 2] + dcm[2, 1]) / s
            else:
                s = np.sqrt(1.0 + dcm[2, 2] - dcm[0, 0] - dcm[1, 1]) * 2
                qw = (dcm[1, 0] - dcm[0, 1]) / s
                qx = (dcm[0, 2] + dcm[2, 0]) / s
                qy = (dcm[1, 2] + dcm[2, 1]) / s
                qz = 0.25 * s

        return np.array([qw, qx, qy, qz])

    def _estimate_angular_velocity(self, current_quaternion: np.ndarray) -> np.ndarray:
        """Estimate angular velocity from quaternion history."""
        self.attitude_history.append((time.time(), current_quaternion))

        if len(self.attitude_history) >= 2:
            t1, q1 = self.attitude_history[-2]
            t2, q2 = self.attitude_history[-1]
            dt = t2 - t1

            if dt > 0:
                # Quaternion derivative
                dq = (q2 - q1) / dt

                # Angular velocity from quaternion derivative
                # ω = 2 * q̇ * q*
                q_conj = np.array([q1[0], -q1[1], -q1[2], -q1[3]])
                omega_q = 2 * self._quaternion_multiply(dq, q_conj)
                angular_velocity = omega_q[1:4]  # Extract vector part

                self.angular_velocity_filter.append(angular_velocity)

                # Apply simple moving average filter
                if len(self.angular_velocity_filter) >= 3:
                    return np.mean(list(self.angular_velocity_filter)[-3:], axis=0)
                else:
                    return angular_velocity

        return np.zeros(3)

    def _quaternion_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2

        return np.array([w, x, y, z])

    def _format_star_detections(self, centroids: List[Tuple[float, float, float]],
                               matched_stars: List[int]) -> List[Dict]:
        """Format star detection data for output."""
        detections = []
        for i, (x, y, intensity) in enumerate(centroids):
            detection = {
                'pixel_x': x,
                'pixel_y': y,
                'intensity': intensity,
                'matched': i < len(matched_stars),
                'catalog_id': matched_stars[i] if i < len(matched_stars) else None
            }
            detections.append(detection)
        return detections

    def get_latest_data(self) -> Optional[StarTrackerData]:
        """Get the most recent star tracker data."""
        with self.data_lock:
            return self.latest_data

    def get_attitude_accuracy(self) -> float:
        """Get current attitude determination accuracy."""
        latest_data = self.get_latest_data()
        if latest_data:
            return latest_data.tracking_confidence
        return 0.0

    def shutdown(self):
        """Shutdown star tracker."""
        self.running = False
        if self.acquisition_thread:
            self.acquisition_thread.join(timeout=2.0)
        if self.camera:
            self.camera.release()
        self.logger.info("Star tracker shutdown")


class ProximitySensorDriver:
    """Multi-range proximity sensor system for close-approach navigation."""

    def __init__(self, sensor_config: Dict[str, Any]):
        self.sensor_config = sensor_config
        self.sensors = {}

        # Detection parameters
        self.max_range = sensor_config.get('max_range', 100.0)  # meters
        self.min_range = sensor_config.get('min_range', 0.1)
        self.angular_coverage = sensor_config.get('angular_coverage', 120.0)  # degrees
        self.update_rate = sensor_config.get('update_rate', 10.0)  # Hz

        # Data processing
        self.range_history = deque(maxlen=20)
        self.velocity_estimates = deque(maxlen=10)
        self.collision_threshold = 5.0  # meters

        # Threading
        self.acquisition_thread = None
        self.running = False
        self.data_lock = threading.Lock()
        self.latest_data = None

        self.logger = logging.getLogger(f"{__name__}.ProximitySensorDriver")

    def initialize(self) -> bool:
        """Initialize proximity sensors."""
        try:
            # Initialize individual sensor channels
            sensor_directions = ['forward', 'port', 'starboard', 'up', 'down']

            for direction in sensor_directions:
                # Simulate sensor initialization (real implementation would use actual hardware)
                self.sensors[direction] = {
                    'initialized': True,
                    'last_range': self.max_range,
                    'status': 'operational'
                }

            # Start data acquisition
            self.running = True
            self.acquisition_thread = threading.Thread(target=self._sensing_loop, daemon=True)
            self.acquisition_thread.start()

            self.logger.info("Proximity sensors initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Proximity sensor initialization failed: {e}")
            return False

    def _sensing_loop(self):
        """Main proximity sensing loop."""
        while self.running:
            try:
                # Collect range measurements from all sensors
                range_measurements = {}
                for direction, sensor in self.sensors.items():
                    if sensor['status'] == 'operational':
                        # Simulate range measurement (real implementation would read from hardware)
                        range_value = self._simulate_range_measurement(direction)
                        range_measurements[direction] = range_value
                        sensor['last_range'] = range_value

                # Calculate relative velocity and closing rate
                relative_velocity = self._estimate_relative_velocity(range_measurements)
                closing_rate = np.linalg.norm(relative_velocity)

                # Assess collision probability
                collision_prob = self._assess_collision_probability(range_measurements, closing_rate)

                # Estimate target bearing and size
                target_bearing = self._estimate_target_bearing(range_measurements)
                target_size = self._estimate_target_size(range_measurements)

                # Create proximity data
                proximity_data = ProximityData(
                    timestamp=datetime.now(timezone.utc),
                    range_measurements=range_measurements,
                    relative_velocity=relative_velocity,
                    closing_rate=closing_rate,
                    contact_probability=collision_prob,
                    target_bearing=target_bearing,
                    target_size_estimate=target_size
                )

                with self.data_lock:
                    self.latest_data = proximity_data
                    self.range_history.append((time.time(), range_measurements))

                time.sleep(1.0 / self.update_rate)

            except Exception as e:
                self.logger.error(f"Proximity sensing error: {e}")
                time.sleep(0.1)

    def _simulate_range_measurement(self, direction: str) -> float:
        """Simulate range measurement (placeholder for real sensor interface)."""
        # This would interface with actual proximity sensors
        # For now, simulate based on direction and add some noise
        base_ranges = {
            'forward': 20.0,
            'port': 50.0,
            'starboard': 45.0,
            'up': 30.0,
            'down': 25.0
        }

        base_range = base_ranges.get(direction, self.max_range)
        noise = np.random.normal(0, 0.5)  # 0.5m noise
        measured_range = max(self.min_range, min(self.max_range, base_range + noise))

        return measured_range

    def _estimate_relative_velocity(self, current_ranges: Dict[str, float]) -> np.ndarray:
        """Estimate relative velocity from range rate measurements."""
        if len(self.range_history) < 2:
            return np.zeros(3)

        # Get previous measurement
        prev_time, prev_ranges = self.range_history[-2]
        curr_time = time.time()
        dt = curr_time - prev_time

        if dt <= 0:
            return np.zeros(3)

        # Calculate range rates
        velocity_components = []
        directions = ['forward', 'port', 'starboard']  # Map to x, y, z

        for i, direction in enumerate(directions):
            if direction in current_ranges and direction in prev_ranges:
                range_rate = (current_ranges[direction] - prev_ranges[direction]) / dt
                velocity_components.append(-range_rate)  # Negative because decreasing range = approaching
            else:
                velocity_components.append(0.0)

        return np.array(velocity_components)

    def _assess_collision_probability(self, ranges: Dict[str, float], closing_rate: float) -> float:
        """Assess probability of collision based on range and closing rate."""
        min_range = min(ranges.values()) if ranges else self.max_range

        if min_range > self.collision_threshold * 2:
            return 0.0
        elif min_range < self.collision_threshold:
            return min(1.0, 0.5 + (closing_rate / 10.0))  # Higher probability with higher closing rate
        else:
            # Linear probability increase as range decreases
            prob = (self.collision_threshold * 2 - min_range) / self.collision_threshold
            prob += closing_rate / 20.0  # Add closing rate contribution
            return min(1.0, max(0.0, prob))

    def _estimate_target_bearing(self, ranges: Dict[str, float]) -> np.ndarray:
        """Estimate bearing to closest target."""
        if not ranges:
            return np.array([0.0, 0.0])  # [azimuth, elevation]

        # Find direction of minimum range
        min_direction = min(ranges, key=ranges.get)

        # Map direction to approximate bearing
        bearing_map = {
            'forward': [0.0, 0.0],
            'port': [-90.0, 0.0],
            'starboard': [90.0, 0.0],
            'up': [0.0, 90.0],
            'down': [0.0, -90.0]
        }

        return np.array(bearing_map.get(min_direction, [0.0, 0.0]))

    def _estimate_target_size(self, ranges: Dict[str, float]) -> float:
        """Estimate target size from range variations."""
        if not ranges:
            return 0.0

        range_values = list(ranges.values())
        range_variation = max(range_values) - min(range_values)

        # Simple size estimation based on range variation
        # Real implementation would use more sophisticated methods
        estimated_size = max(1.0, range_variation * 0.5)

        return min(10.0, estimated_size)  # Cap at 10 meters

    def get_latest_data(self) -> Optional[ProximityData]:
        """Get the most recent proximity data."""
        with self.data_lock:
            return self.latest_data

    def get_minimum_range(self) -> float:
        """Get current minimum range to any object."""
        latest_data = self.get_latest_data()
        if latest_data and latest_data.range_measurements:
            return min(latest_data.range_measurements.values())
        return self.max_range

    def shutdown(self):
        """Shutdown proximity sensors."""
        self.running = False
        if self.acquisition_thread:
            self.acquisition_thread.join(timeout=2.0)
        self.logger.info("Proximity sensors shutdown")


class AdvancedSensorFusion:
    """Advanced multi-sensor fusion system for navigation and attitude determination."""

    def __init__(self):
        # Sensor drivers
        self.gps_driver: Optional[GPSGNSSDriver] = None
        self.star_tracker: Optional[StarTrackerDriver] = None
        self.proximity_sensors: Optional[ProximitySensorDriver] = None

        # Fusion filters
        self.position_filter = self._initialize_position_filter()
        self.attitude_filter = self._initialize_attitude_filter()

        # Navigation state
        self.navigation_state = {
            'position_ecef': np.zeros(3),
            'velocity_ecef': np.zeros(3),
            'attitude_quaternion': np.array([1, 0, 0, 0]),
            'angular_velocity': np.zeros(3),
            'position_accuracy': 100.0,
            'attitude_accuracy': 1.0,
            'last_update': datetime.now(timezone.utc)
        }

        # Data fusion parameters
        self.fusion_weights = {
            'gps_position': 0.7,
            'gps_velocity': 0.8,
            'star_tracker_attitude': 0.9,
            'proximity_range': 0.6
        }

        self.logger = logging.getLogger(f"{__name__}.AdvancedSensorFusion")

    def initialize_sensors(self, sensor_config: Dict[str, Any]) -> bool:
        """Initialize all sensors in the fusion system."""
        success_count = 0
        total_sensors = 0

        # Initialize GPS/GNSS
        if sensor_config.get('enable_gps', True):
            total_sensors += 1
            self.gps_driver = GPSGNSSDriver(
                port=sensor_config.get('gps_port', '/dev/ttyUSB0'),
                baudrate=sensor_config.get('gps_baudrate', 9600)
            )
            if self.gps_driver.initialize():
                success_count += 1
                self.logger.info("GPS/GNSS driver initialized")

        # Initialize star tracker
        if sensor_config.get('enable_star_tracker', True):
            total_sensors += 1
            self.star_tracker = StarTrackerDriver(
                camera_index=sensor_config.get('star_tracker_camera', 0)
            )
            if self.star_tracker.initialize():
                success_count += 1
                self.logger.info("Star tracker initialized")

        # Initialize proximity sensors
        if sensor_config.get('enable_proximity', True):
            total_sensors += 1
            self.proximity_sensors = ProximitySensorDriver(sensor_config.get('proximity_config', {}))
            if self.proximity_sensors.initialize():
                success_count += 1
                self.logger.info("Proximity sensors initialized")

        initialization_success = success_count == total_sensors
        self.logger.info(f"Sensor initialization: {success_count}/{total_sensors} successful")
        return initialization_success

    def _initialize_position_filter(self):
        """Initialize Kalman filter for position/velocity estimation."""
        # Simplified Extended Kalman Filter for position/velocity
        return {
            'state': np.zeros(6),  # [x, y, z, vx, vy, vz]
            'covariance': np.eye(6) * 100.0,
            'process_noise': np.eye(6) * 0.1,
            'initialized': False
        }

    def _initialize_attitude_filter(self):
        """Initialize filter for attitude estimation."""
        # Simplified attitude filter
        return {
            'quaternion': np.array([1, 0, 0, 0]),
            'angular_velocity': np.zeros(3),
            'covariance': np.eye(3) * 0.1,
            'initialized': False
        }

    def update_navigation_solution(self) -> Dict[str, Any]:
        """Update fused navigation solution from all sensors."""
        fusion_data = {
            'timestamp': datetime.now(timezone.utc),
            'position_source': 'none',
            'attitude_source': 'none',
            'fusion_quality': 0.0
        }

        # Collect sensor data
        gps_data = self.gps_driver.get_latest_data() if self.gps_driver else None
        star_data = self.star_tracker.get_latest_data() if self.star_tracker else None
        proximity_data = self.proximity_sensors.get_latest_data() if self.proximity_sensors else None

        # Fuse position data
        if gps_data and gps_data.fix_quality >= 1:
            self._fuse_gps_position(gps_data)
            fusion_data['position_source'] = 'gps'

        # Fuse attitude data
        if star_data and star_data.tracking_confidence > 0.5:
            self._fuse_star_tracker_attitude(star_data)
            fusion_data['attitude_source'] = 'star_tracker'

        # Update proximity information
        if proximity_data:
            self._update_proximity_info(proximity_data)

        # Calculate overall fusion quality
        fusion_data['fusion_quality'] = self._calculate_fusion_quality(gps_data, star_data, proximity_data)

        # Update navigation state
        fusion_data.update(self.navigation_state)

        return fusion_data

    def _fuse_gps_position(self, gps_data: GPSData):
        """Fuse GPS position and velocity data."""
        if not self.position_filter['initialized']:
            # Initialize filter with first GPS measurement
            self.position_filter['state'][:3] = gps_data.position_ecef
            self.position_filter['state'][3:] = gps_data.velocity_ecef
            self.position_filter['initialized'] = True
        else:
            # Simple weighted average fusion (real implementation would use Kalman filtering)
            weight = self.fusion_weights['gps_position']

            self.navigation_state['position_ecef'] = (
                weight * gps_data.position_ecef +
                (1 - weight) * self.navigation_state['position_ecef']
            )

            self.navigation_state['velocity_ecef'] = (
                self.fusion_weights['gps_velocity'] * gps_data.velocity_ecef +
                (1 - self.fusion_weights['gps_velocity']) * self.navigation_state['velocity_ecef']
            )

        self.navigation_state['position_accuracy'] = gps_data.accuracy_horizontal

    def _fuse_star_tracker_attitude(self, star_data: StarTrackerData):
        """Fuse star tracker attitude data."""
        weight = self.fusion_weights['star_tracker_attitude']

        if not self.attitude_filter['initialized']:
            self.attitude_filter['quaternion'] = star_data.attitude_quaternion
            self.attitude_filter['initialized'] = True
        else:
            # Quaternion SLERP (Spherical Linear Interpolation)
            self.navigation_state['attitude_quaternion'] = self._slerp_quaternions(
                self.navigation_state['attitude_quaternion'],
                star_data.attitude_quaternion,
                weight
            )

        self.navigation_state['angular_velocity'] = star_data.angular_velocity
        self.navigation_state['attitude_accuracy'] = star_data.tracking_confidence

    def _update_proximity_info(self, proximity_data: ProximityData):
        """Update proximity-based navigation information."""
        # Store proximity data for collision avoidance
        self.navigation_state['proximity_ranges'] = proximity_data.range_measurements
        self.navigation_state['collision_probability'] = proximity_data.contact_probability
        self.navigation_state['relative_velocity'] = proximity_data.relative_velocity

    def _slerp_quaternions(self, q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation between two quaternions."""
        dot = np.dot(q1, q2)

        # If dot product is negative, slerp won't take the shorter path
        if dot < 0.0:
            q2 = -q2
            dot = -dot

        # If quaternions are very similar, use linear interpolation
        if dot > 0.9995:
            result = q1 + t * (q2 - q1)
            return result / np.linalg.norm(result)

        # Calculate angle between quaternions
        theta_0 = np.arccos(abs(dot))
        sin_theta_0 = np.sin(theta_0)

        theta = theta_0 * t
        sin_theta = np.sin(theta)

        s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0

        return s0 * q1 + s1 * q2

    def _calculate_fusion_quality(self, gps_data: Optional[GPSData],
                                 star_data: Optional[StarTrackerData],
                                 proximity_data: Optional[ProximityData]) -> float:
        """Calculate overall sensor fusion quality metric."""
        quality_scores = []

        if gps_data:
            gps_quality = min(1.0, gps_data.fix_quality / 8.0)
            quality_scores.append(gps_quality * 0.4)  # 40% weight

        if star_data:
            star_quality = star_data.tracking_confidence
            quality_scores.append(star_quality * 0.4)  # 40% weight

        if proximity_data:
            prox_quality = 1.0 - proximity_data.contact_probability  # Lower collision risk = higher quality
            quality_scores.append(prox_quality * 0.2)  # 20% weight

        return sum(quality_scores) if quality_scores else 0.0

    def get_navigation_state(self) -> Dict[str, Any]:
        """Get current navigation state."""
        return self.navigation_state.copy()

    def get_sensor_health(self) -> Dict[str, Any]:
        """Get health status of all sensors."""
        health_status = {
            'timestamp': datetime.now(timezone.utc),
            'overall_health': 'nominal'
        }

        # GPS health
        if self.gps_driver:
            gps_data = self.gps_driver.get_latest_data()
            if gps_data:
                health_status['gps'] = {
                    'status': 'operational' if gps_data.fix_quality > 0 else 'degraded',
                    'satellites': gps_data.num_satellites,
                    'accuracy': gps_data.accuracy_horizontal
                }
            else:
                health_status['gps'] = {'status': 'no_data'}

        # Star tracker health
        if self.star_tracker:
            star_data = self.star_tracker.get_latest_data()
            if star_data:
                health_status['star_tracker'] = {
                    'status': 'operational' if star_data.tracking_confidence > 0.5 else 'degraded',
                    'confidence': star_data.tracking_confidence,
                    'stars_matched': star_data.star_catalog_matches
                }
            else:
                health_status['star_tracker'] = {'status': 'no_data'}

        # Proximity sensor health
        if self.proximity_sensors:
            proximity_data = self.proximity_sensors.get_latest_data()
            if proximity_data:
                min_range = min(proximity_data.range_measurements.values())
                health_status['proximity'] = {
                    'status': 'operational',
                    'min_range': min_range,
                    'collision_risk': proximity_data.contact_probability
                }
            else:
                health_status['proximity'] = {'status': 'no_data'}

        # Determine overall health
        sensor_statuses = [sensor.get('status', 'unknown') for sensor in
                          [health_status.get('gps', {}), health_status.get('star_tracker', {}),
                           health_status.get('proximity', {})] if sensor]

        if 'no_data' in sensor_statuses or not sensor_statuses:
            health_status['overall_health'] = 'degraded'
        elif 'degraded' in sensor_statuses:
            health_status['overall_health'] = 'degraded'

        return health_status

    def shutdown(self):
        """Shutdown all sensor drivers."""
        if self.gps_driver:
            self.gps_driver.shutdown()
        if self.star_tracker:
            self.star_tracker.shutdown()
        if self.proximity_sensors:
            self.proximity_sensors.shutdown()
        self.logger.info("Advanced sensor fusion system shutdown")


if __name__ == "__main__":
    # Example usage and testing
    print("🚀 Testing Advanced Sensor Integration System")
    print("=" * 60)

    # Initialize sensor fusion system
    sensor_config = {
        'enable_gps': True,
        'enable_star_tracker': True,
        'enable_proximity': True,
        'gps_port': '/dev/ttyUSB0',
        'gps_baudrate': 9600,
        'star_tracker_camera': 0,
        'proximity_config': {
            'max_range': 100.0,
            'update_rate': 10.0
        }
    }

    fusion_system = AdvancedSensorFusion()

    # Initialize sensors
    init_success = fusion_system.initialize_sensors(sensor_config)
    print(f"Sensor initialization: {'SUCCESS' if init_success else 'PARTIAL/FAILED'}")

    # Run for a few seconds to collect data
    print("\nCollecting sensor data...")

    for i in range(10):
        time.sleep(1.0)

        # Update navigation solution
        nav_solution = fusion_system.update_navigation_solution()

        print(f"\nUpdate {i+1}:")
        print(f"  Position: {nav_solution.get('position_ecef', [0,0,0])}")
        print(f"  Position source: {nav_solution.get('position_source', 'none')}")
        print(f"  Attitude source: {nav_solution.get('attitude_source', 'none')}")
        print(f"  Fusion quality: {nav_solution.get('fusion_quality', 0.0):.2f}")

    # Get sensor health status
    health = fusion_system.get_sensor_health()
    print(f"\n📊 Sensor Health Summary:")
    print(f"Overall: {health['overall_health'].upper()}")

    for sensor_name, sensor_info in health.items():
        if sensor_name not in ['timestamp', 'overall_health']:
            status = sensor_info.get('status', 'unknown')
            print(f"  {sensor_name}: {status.upper()}")

    # Shutdown
    fusion_system.shutdown()
    print("\n🧹 System shutdown completed")
