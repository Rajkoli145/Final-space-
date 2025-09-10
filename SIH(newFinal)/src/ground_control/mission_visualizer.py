"""
NEW PHASE 3 - Advanced Mission Visualization System
Real-time 3D visualization and monitoring for spacecraft docking missions.

This module provides comprehensive visualization capabilities including 3D trajectory
plotting, real-time mission status display, system health monitoring, and interactive
mission control interfaces for ground control operations.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.utils
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from datetime import datetime, timezone, timedelta
import json
import logging
import time
import threading
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
import cv2
import base64
import io
from PIL import Image
import warnings
warnings.filterwarnings('ignore')


class VisualizationType(Enum):
    """Types of visualizations available"""
    TRAJECTORY_3D = "trajectory_3d"
    SYSTEM_HEALTH = "system_health"
    MISSION_TIMELINE = "mission_timeline"
    SENSOR_DATA = "sensor_data"
    PERFORMANCE_METRICS = "performance_metrics"
    ORBITAL_VIEW = "orbital_view"
    DOCKING_APPROACH = "docking_approach"
    FLEET_FORMATION = "fleet_formation"
    TELEMETRY_DASHBOARD = "telemetry_dashboard"


class DisplayMode(Enum):
    """Display modes for visualizations"""
    REAL_TIME = "real_time"
    HISTORICAL = "historical"
    PREDICTIVE = "predictive"
    COMPARISON = "comparison"


@dataclass
class VisualizationConfig:
    """Configuration for visualization rendering"""
    width: int = 1200
    height: int = 800
    theme: str = "plotly_dark"
    color_scheme: str = "viridis"
    animation_speed: float = 1.0
    update_interval: float = 1.0
    max_points: int = 1000
    enable_animation: bool = True
    show_grid: bool = True
    show_axes: bool = True


@dataclass
class TrajectoryPoint:
    """3D trajectory point data"""
    timestamp: float
    position: List[float]  # [x, y, z] in meters
    velocity: List[float]  # [vx, vy, vz] in m/s
    attitude: List[float]  # [roll, pitch, yaw] in radians
    spacecraft_id: str
    mission_phase: str
    health_score: float = 1.0
    fuel_level: float = 100.0
    power_level: float = 100.0


@dataclass
class SystemHealthData:
    """System health monitoring data"""
    timestamp: float
    spacecraft_id: str
    subsystems: Dict[str, float]  # subsystem_name -> health_score
    overall_health: float
    alerts: List[Dict[str, Any]]
    temperature: float
    pressure: float
    power_consumption: float


@dataclass
class MissionPhase:
    """Mission phase definition"""
    phase_id: str
    name: str
    start_time: float
    duration: float
    objectives: List[str]
    success_criteria: Dict[str, Any]
    status: str = "pending"  # pending, active, completed, failed


class Advanced3DVisualizer:
    """Advanced 3D visualization system"""

    def __init__(self, config: VisualizationConfig = None):
        self.config = config or VisualizationConfig()
        self.logger = logging.getLogger(__name__)

    def create_trajectory_visualization(self, trajectory_data: List[TrajectoryPoint],
                                      target_position: List[float] = [0, 0, 0],
                                      show_velocity_vectors: bool = True) -> str:
        """Create 3D trajectory visualization with advanced features"""

        if not trajectory_data:
            return self._create_empty_plot("No trajectory data available")

        # Extract position data
        positions = np.array([point.position for point in trajectory_data])
        velocities = np.array([point.velocity for point in trajectory_data])
        timestamps = np.array([point.timestamp for point in trajectory_data])
        health_scores = np.array([point.health_score for point in trajectory_data])

        # Create 3D scatter plot
        fig = go.Figure()

        # Main trajectory line
        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode='lines+markers',
            line=dict(
                color=health_scores,
                colorscale='RdYlGn',
                width=3,
                colorbar=dict(title="Health Score")
            ),
            marker=dict(
                size=4,
                color=health_scores,
                colorscale='RdYlGn',
                opacity=0.8
            ),
            text=[f"Time: {datetime.fromtimestamp(t).strftime('%H:%M:%S')}<br>"
                  f"Health: {h:.2f}<br>"
                  f"Position: ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})"
                  for t, h, p in zip(timestamps, health_scores, positions)],
            hovertemplate='%{text}<extra></extra>',
            name='Spacecraft Trajectory'
        ))

        # Current position (latest point)
        if len(positions) > 0:
            current_pos = positions[-1]
            fig.add_trace(go.Scatter3d(
                x=[current_pos[0]],
                y=[current_pos[1]],
                z=[current_pos[2]],
                mode='markers',
                marker=dict(size=12, color='yellow', symbol='diamond'),
                name='Current Position'
            ))

        # Target position
        fig.add_trace(go.Scatter3d(
            x=[target_position[0]],
            y=[target_position[1]],
            z=[target_position[2]],
            mode='markers',
            marker=dict(size=15, color='red', symbol='square'),
            name='Target'
        ))

        # Velocity vectors (subsample for performance)
        if show_velocity_vectors and len(positions) > 0:
            step = max(1, len(positions) // 20)  # Show max 20 vectors
            for i in range(0, len(positions), step):
                pos = positions[i]
                vel = velocities[i] * 50  # Scale for visibility

                fig.add_trace(go.Scatter3d(
                    x=[pos[0], pos[0] + vel[0]],
                    y=[pos[1], pos[1] + vel[1]],
                    z=[pos[2], pos[2] + vel[2]],
                    mode='lines',
                    line=dict(color='cyan', width=2),
                    showlegend=False,
                    hoverinfo='skip'
                ))

        # Safety zone (sphere around target)
        if target_position == [0, 0, 0]:  # Only for docking scenario
            safety_radius = 100  # meters
            u = np.linspace(0, 2 * np.pi, 30)
            v = np.linspace(0, np.pi, 20)
            x_sphere = safety_radius * np.outer(np.cos(u), np.sin(v))
            y_sphere = safety_radius * np.outer(np.sin(u), np.sin(v))
            z_sphere = safety_radius * np.outer(np.ones(np.size(u)), np.cos(v))

            fig.add_trace(go.Surface(
                x=x_sphere, y=y_sphere, z=z_sphere,
                opacity=0.2,
                colorscale=[[0, 'red'], [1, 'red']],
                showscale=False,
                name='Safety Zone'
            ))

        # Update layout
        fig.update_layout(
            title="3D Spacecraft Trajectory Visualization",
            scene=dict(
                xaxis_title='X (meters)',
                yaxis_title='Y (meters)',
                zaxis_title='Z (meters)',
                bgcolor='black',
                xaxis=dict(gridcolor='gray'),
                yaxis=dict(gridcolor='gray'),
                zaxis=dict(gridcolor='gray'),
                aspectmode='cube'
            ),
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height,
            showlegend=True,
            legend=dict(x=0, y=1)
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def create_orbital_view(self, trajectory_data: List[TrajectoryPoint],
                           earth_radius: float = 6371000) -> str:
        """Create orbital view visualization"""

        if not trajectory_data:
            return self._create_empty_plot("No orbital data available")

        positions = np.array([point.position for point in trajectory_data])

        # Create Earth sphere
        fig = go.Figure()

        # Earth surface
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 25)
        x_earth = earth_radius * np.outer(np.cos(u), np.sin(v))
        y_earth = earth_radius * np.outer(np.sin(u), np.sin(v))
        z_earth = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))

        fig.add_trace(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale=[[0, 'blue'], [1, 'green']],
            opacity=0.8,
            showscale=False,
            name='Earth'
        ))

        # Orbital trajectory
        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode='lines+markers',
            line=dict(color='yellow', width=4),
            marker=dict(size=3, color='yellow'),
            name='Orbital Trajectory'
        ))

        # Current position
        if len(positions) > 0:
            current_pos = positions[-1]
            fig.add_trace(go.Scatter3d(
                x=[current_pos[0]],
                y=[current_pos[1]],
                z=[current_pos[2]],
                mode='markers',
                marker=dict(size=12, color='red', symbol='diamond'),
                name='Spacecraft'
            ))

        fig.update_layout(
            title="Orbital View - Spacecraft Position",
            scene=dict(
                xaxis_title='X (meters)',
                yaxis_title='Y (meters)',
                zaxis_title='Z (meters)',
                bgcolor='black',
                aspectmode='cube'
            ),
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def create_docking_approach_view(self, trajectory_data: List[TrajectoryPoint],
                                   target_spacecraft_model: Dict[str, Any] = None) -> str:
        """Create detailed docking approach visualization"""

        if not trajectory_data:
            return self._create_empty_plot("No docking approach data available")

        # Filter for final approach phase (within 1km)
        approach_data = [point for point in trajectory_data
                        if np.linalg.norm(point.position) <= 1000]

        if not approach_data:
            return self._create_empty_plot("No approach data within 1km range")

        positions = np.array([point.position for point in approach_data])

        fig = go.Figure()

        # Approach trajectory with color coding by distance
        distances = np.linalg.norm(positions, axis=1)

        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode='lines+markers',
            line=dict(
                color=distances,
                colorscale='Plasma_r',
                width=4,
                colorbar=dict(title="Distance to Target (m)")
            ),
            marker=dict(
                size=5,
                color=distances,
                colorscale='Plasma_r'
            ),
            name='Approach Trajectory'
        ))

        # Target spacecraft (simplified model)
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode='markers',
            marker=dict(size=20, color='red', symbol='square'),
            name='Target Spacecraft'
        ))

        # Docking port orientation
        fig.add_trace(go.Scatter3d(
            x=[0, 10], y=[0, 0], z=[0, 0],
            mode='lines',
            line=dict(color='red', width=6),
            name='Docking Port'
        ))

        # Approach corridor (cone)
        cone_height = 200
        cone_radius = 50
        theta = np.linspace(0, 2*np.pi, 20)

        # Cone surface points
        for r in [cone_radius * 0.5, cone_radius]:
            x_cone = [0] + [r * np.cos(t) for t in theta] + [0]
            y_cone = [0] + [r * np.sin(t) for t in theta] + [0]
            z_cone = [0] + [cone_height] * len(theta) + [0]

            fig.add_trace(go.Scatter3d(
                x=x_cone, y=y_cone, z=z_cone,
                mode='lines',
                line=dict(color='orange', width=2),
                opacity=0.3,
                showlegend=False
            ))

        # Keep-out zone
        keep_out_radius = 20
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 10)
        x_sphere = keep_out_radius * np.outer(np.cos(u), np.sin(v))
        y_sphere = keep_out_radius * np.outer(np.sin(u), np.sin(v))
        z_sphere = keep_out_radius * np.outer(np.ones(np.size(u)), np.cos(v))

        fig.add_trace(go.Surface(
            x=x_sphere, y=y_sphere, z=z_sphere,
            opacity=0.3,
            colorscale=[[0, 'red'], [1, 'red']],
            showscale=False,
            name='Keep-Out Zone'
        ))

        fig.update_layout(
            title="Docking Approach - Final Phase",
            scene=dict(
                xaxis_title='X (meters)',
                yaxis_title='Y (meters)',
                zaxis_title='Z (meters)',
                bgcolor='black',
                aspectmode='cube',
                camera=dict(
                    eye=dict(x=2, y=2, z=1.5)
                )
            ),
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def _create_empty_plot(self, message: str) -> str:
        """Create empty plot with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=20)
        )
        fig.update_layout(
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


class SystemHealthVisualizer:
    """System health monitoring and visualization"""

    def __init__(self, config: VisualizationConfig = None):
        self.config = config or VisualizationConfig()
        self.logger = logging.getLogger(__name__)

    def create_health_dashboard(self, health_data: SystemHealthData) -> str:
        """Create comprehensive system health dashboard"""

        subsystems = health_data.subsystems
        if not subsystems:
            return self._create_empty_dashboard("No health data available")

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('System Health Overview', 'Health Trends',
                          'Temperature & Power', 'Alert Status'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "indicator"}]]
        )

        # 1. System health bar chart
        components = list(subsystems.keys())
        health_scores = list(subsystems.values())
        colors = ['red' if score < 0.6 else 'orange' if score < 0.8 else 'green'
                 for score in health_scores]

        fig.add_trace(
            go.Bar(x=components, y=health_scores, marker_color=colors,
                   name='Health Scores'),
            row=1, col=1
        )

        # 2. Health trends (mock data for demonstration)
        time_points = np.linspace(0, 24, 50)  # 24 hours
        for component in components[:3]:  # Show top 3 components
            trend = 0.9 + 0.1 * np.sin(time_points/4) + np.random.normal(0, 0.02, len(time_points))
            trend = np.clip(trend, 0, 1)

            fig.add_trace(
                go.Scatter(x=time_points, y=trend, mode='lines',
                          name=f'{component} Trend'),
                row=1, col=2
            )

        # 3. Temperature and power
        temp_time = np.linspace(0, 24, 100)
        temperature = health_data.temperature + 5 * np.sin(temp_time/6) + np.random.normal(0, 1, len(temp_time))
        power_consumption = health_data.power_consumption + 10 * np.sin(temp_time/8) + np.random.normal(0, 2, len(temp_time))

        fig.add_trace(
            go.Scatter(x=temp_time, y=temperature, mode='lines',
                      name='Temperature (°C)', line=dict(color='red')),
            row=2, col=1
        )

        fig.add_trace(
            go.Scatter(x=temp_time, y=power_consumption, mode='lines',
                      name='Power (W)', yaxis='y2', line=dict(color='blue')),
            row=2, col=1
        )

        # 4. Overall health indicator
        overall_health = health_data.overall_health
        color = "red" if overall_health < 0.6 else "orange" if overall_health < 0.8 else "green"

        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=overall_health * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Overall Health %"},
                delta={'reference': 90},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 60], 'color': "lightgray"},
                        {'range': [60, 80], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            title=f"System Health Dashboard - {health_data.spacecraft_id}",
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height,
            showlegend=True
        )

        # Update y-axes
        fig.update_yaxes(title_text="Health Score", range=[0, 1], row=1, col=1)
        fig.update_yaxes(title_text="Health Score", range=[0, 1], row=1, col=2)
        fig.update_yaxes(title_text="Temperature (°C)", row=2, col=1)

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def create_alert_visualization(self, alerts: List[Dict[str, Any]]) -> str:
        """Create alert status visualization"""

        if not alerts:
            return self._create_empty_dashboard("No active alerts")

        # Group alerts by severity
        severity_counts = {}
        for alert in alerts:
            severity = alert.get('severity', 'info')
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        # Create pie chart
        fig = go.Figure(data=go.Pie(
            labels=list(severity_counts.keys()),
            values=list(severity_counts.values()),
            hole=0.3,
            marker_colors=['red', 'orange', 'yellow', 'blue']
        ))

        fig.update_layout(
            title="Alert Distribution by Severity",
            template=self.config.theme,
            width=self.config.width // 2,
            height=self.config.height // 2
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def _create_empty_dashboard(self, message: str) -> str:
        """Create empty dashboard with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=20)
        )
        fig.update_layout(
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


class MissionTimelineVisualizer:
    """Mission timeline and phase visualization"""

    def __init__(self, config: VisualizationConfig = None):
        self.config = config or VisualizationConfig()
        self.logger = logging.getLogger(__name__)

    def create_mission_timeline(self, mission_phases: List[MissionPhase],
                              current_time: float = None) -> str:
        """Create interactive mission timeline"""

        if not mission_phases:
            return self._create_empty_timeline("No mission phases defined")

        current_time = current_time or time.time()

        # Prepare timeline data
        phase_names = []
        start_times = []
        durations = []
        colors = []
        statuses = []

        for phase in mission_phases:
            phase_names.append(phase.name)
            start_times.append(datetime.fromtimestamp(phase.start_time))
            durations.append(phase.duration / 3600)  # Convert to hours

            # Color coding based on status
            if phase.status == 'completed':
                colors.append('green')
            elif phase.status == 'active':
                colors.append('blue')
            elif phase.status == 'failed':
                colors.append('red')
            else:
                colors.append('gray')

            statuses.append(phase.status)

        # Create Gantt chart
        fig = go.Figure()

        for i, (name, start, duration, color, status) in enumerate(
            zip(phase_names, start_times, durations, colors, statuses)
        ):
            fig.add_trace(go.Bar(
                x=[duration],
                y=[name],
                orientation='h',
                base=start,
                marker_color=color,
                text=f'{status.capitalize()} ({duration:.1f}h)',
                textposition='inside',
                name=name,
                hovertemplate=f'<b>{name}</b><br>'
                             f'Start: {start}<br>'
                             f'Duration: {duration:.1f} hours<br>'
                             f'Status: {status}<extra></extra>'
            ))

        # Add current time line
        if current_time:
            current_dt = datetime.fromtimestamp(current_time)
            fig.add_vline(
                x=current_dt,
                line_dash="dash",
                line_color="yellow",
                annotation_text="Current Time",
                annotation_position="top"
            )

        fig.update_layout(
            title="Mission Timeline",
            xaxis_title="Time",
            yaxis_title="Mission Phases",
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height,
            showlegend=False
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def create_phase_progress(self, current_phase: MissionPhase,
                            progress_percentage: float) -> str:
        """Create current phase progress visualization"""

        fig = go.Figure()

        # Progress indicator
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=progress_percentage,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Phase: {current_phase.name}"},
            delta={'reference': 100, 'suffix': '%'},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "gray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))

        fig.update_layout(
            template=self.config.theme,
            width=self.config.width // 2,
            height=self.config.height // 2
        )

        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    def _create_empty_timeline(self, message: str) -> str:
        """Create empty timeline with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=20)
        )
        fig.update_layout(
            template=self.config.theme,
            width=self.config.width,
            height=self.config.height
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


class PerformanceMetricsVisualizer:
    """Performance metrics and analytics visualization"""

    def __init__(self, config: VisualizationConfig = None):
        self.config = config or VisualizationConfig()
        self.logger = logging.getLogger(__name__)

    def create_metrics_dashboard(self, metrics_data: Dict[str, List[float]],
                               timestamps: List[float]) -> str:
        """Create comprehensive performance metrics dashboard"""

        if not metrics_data:
            return self._create_empty_metrics("No performance data available")

        # Create subplots for different metric categories
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Navigation Accuracy', 'Fuel Consumption',
                          'System Efficiency', 'Communication Quality'),
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"secondary_y": True}, {"secondary_y": True}]]
        )

        time_labels = [datetime.fromtimestamp(ts).strftime('%H:%M') for ts in timestamps]

        # Navigation accuracy metrics
        if 'position_error' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['position_error'],
                          mode='lines', name='Position Error (m)',
                          line=dict(color='red')),
                row=1, col=1
            )

        if 'velocity_error' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['velocity_error'],
                          mode='lines', name='Velocity Error (m/s)',
                          line=dict(color='orange')),
                row=1, col=1, secondary_y=True
            )

        # Fuel consumption
        if 'fuel_consumption_rate' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['fuel_consumption_rate'],
                          mode='lines', name='Fuel Rate (kg/s)',
                          line=dict(color='blue')),
                row=1, col=2
            )

        if 'total_fuel_used' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['total_fuel_used'],
                          mode='lines', name='Total Fuel Used (kg)',
                          line=dict(color='darkblue')),
                row=1, col=2, secondary_y=True
            )

        # System efficiency
        if 'cpu_usage' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['cpu_usage'],
                          mode='lines', name='CPU Usage (%)',
                          line=dict(color='green')),
                row=2, col=1
            )

        if 'memory_usage' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['memory_usage'],
                          mode='lines', name='Memory Usage (%)',
                          line=dict(color='lightgreen')),
                row=2, col=1, secondary_y=True
            )

        # Communication quality
        if 'signal_strength' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['signal_strength'],
                          mode='lines', name='Signal Strength (dBm)',
                          line=dict(color='purple')),
                row=2, col=2
            )

        if 'data_rate' in metrics_data:
            fig.add_trace(
                go.Scatter(x=time_labels, y=metrics_data['data_rate'],
                          mode='lines', name='Data Rate (Mbps)',
                          line=dict(color='magenta')),
                row=2, col=2, secondary_y=True
            )

        # Update
