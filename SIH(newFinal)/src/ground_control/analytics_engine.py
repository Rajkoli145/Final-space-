"""
NEW PHASE 3 - Ground Control Analytics Engine
Advanced mission performance analysis, insights generation, and predictive analytics system.

This module provides comprehensive analytics capabilities including real-time performance
monitoring, trend analysis, predictive modeling, mission optimization recommendations,
and automated reporting for spacecraft docking operations.
"""

import asyncio
import json
import logging
import time
import threading
import statistics
import pickle
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sqlite3
import queue
import warnings
warnings.filterwarnings('ignore')


class AnalysisType(Enum):
    """Types of analytics available"""
    PERFORMANCE = "performance"
    TREND = "trend"
    ANOMALY = "anomaly"
    PREDICTION = "prediction"
    CORRELATION = "correlation"
    EFFICIENCY = "efficiency"
    OPTIMIZATION = "optimization"
    COMPARISON = "comparison"


class MetricCategory(Enum):
    """Categories of metrics for analysis"""
    NAVIGATION = "navigation"
    PROPULSION = "propulsion"
    POWER = "power"
    THERMAL = "thermal"
    COMMUNICATION = "communication"
    MISSION = "mission"
    SYSTEM = "system"
    SAFETY = "safety"


class InsightPriority(Enum):
    """Priority levels for insights"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class PerformanceMetric:
    """Performance metric data structure"""
    metric_id: str
    name: str
    category: str
    value: float
    unit: str
    timestamp: float
    spacecraft_id: str
    target_value: Optional[float] = None
    acceptable_range: Optional[Tuple[float, float]] = None
    quality_score: float = 1.0
    source: str = "telemetry"


@dataclass
class AnalysisResult:
    """Analysis result data structure"""
    analysis_id: str
    analysis_type: str
    timestamp: float
    spacecraft_id: str
    metric_category: str
    results: Dict[str, Any]
    insights: List[str]
    recommendations: List[str]
    confidence_score: float
    data_quality: float = 1.0
    processing_time: float = 0.0


@dataclass
class Insight:
    """Generated insight data structure"""
    insight_id: str
    timestamp: float
    priority: int
    category: str
    title: str
    description: str
    impact: str
    recommendations: List[str]
    supporting_data: Dict[str, Any]
    confidence: float
    expires_at: Optional[float] = None


@dataclass
class TrendAnalysis:
    """Trend analysis results"""
    parameter: str
    direction: str  # increasing, decreasing, stable, oscillating
    trend_strength: float  # 0-1
    rate_of_change: float
    prediction_horizon: float
    predicted_values: List[float]
    confidence_interval: Tuple[float, float]
    anomaly_score: float
    seasonal_component: Optional[List[float]] = None


class StatisticalAnalyzer:
    """Statistical analysis and trend detection"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def analyze_trend(self, data: List[float], timestamps: List[float],
                     prediction_horizon: int = 100) -> TrendAnalysis:
        """Comprehensive trend analysis"""
        if len(data) < 5:
            return self._empty_trend_analysis()

        try:
            data_array = np.array(data)
            time_array = np.array(timestamps)

            # Basic trend analysis using linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                range(len(data)), data_array
            )

            # Determine trend direction
            if abs(slope) < std_err:
                direction = "stable"
            elif slope > 0:
                direction = "increasing"
            else:
                direction = "decreasing"

            # Calculate trend strength
            trend_strength = abs(r_value)

            # Detect oscillations using FFT
            if len(data) >= 10:
                fft = np.fft.fft(data_array - np.mean(data_array))
                frequencies = np.fft.fftfreq(len(data_array))
                dominant_freq_idx = np.argmax(np.abs(fft[1:len(fft)//2])) + 1

                if np.abs(fft[dominant_freq_idx]) > 0.3 * np.abs(fft[0]):
                    direction = "oscillating"

            # Predictions
            future_indices = np.arange(len(data), len(data) + prediction_horizon)
            predicted_values = [slope * i + intercept for i in future_indices]

            # Confidence interval (simplified)
            prediction_std = np.std(data_array - (slope * np.arange(len(data)) + intercept))
            confidence_interval = (
                predicted_values[-1] - 2 * prediction_std,
                predicted_values[-1] + 2 * prediction_std
            )

            # Anomaly detection using z-score
            z_scores = np.abs(stats.zscore(data_array))
            anomaly_score = np.max(z_scores) if len(z_scores) > 0 else 0.0

            # Seasonal decomposition (simplified)
            seasonal_component = None
            if len(data) >= 24:  # Need enough data for seasonal analysis
                try:
                    # Simple moving average detrending
                    window = min(12, len(data) // 4)
                    trend_line = pd.Series(data).rolling(window=window, center=True).mean()
                    detrended = np.array(data) - trend_line.fillna(method='bfill').fillna(method='ffill')
                    seasonal_component = detrended.tolist()
                except:
                    pass

            return TrendAnalysis(
                parameter="analyzed_parameter",
                direction=direction,
                trend_strength=trend_strength,
                rate_of_change=slope,
                prediction_horizon=prediction_horizon,
                predicted_values=predicted_values,
                confidence_interval=confidence_interval,
                anomaly_score=anomaly_score / 3.0 if anomaly_score > 0 else 0.0,  # Normalize to 0-1
                seasonal_component=seasonal_component
            )

        except Exception as e:
            self.logger.error(f"Trend analysis failed: {e}")
            return self._empty_trend_analysis()

    def detect_correlations(self, metrics_data: Dict[str, List[float]],
                           threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Detect correlations between metrics"""
        correlations = []

        try:
            metric_names = list(metrics_data.keys())

            for i, metric1 in enumerate(metric_names):
                for j, metric2 in enumerate(metric_names[i+1:], i+1):
                    data1 = np.array(metrics_data[metric1])
                    data2 = np.array(metrics_data[metric2])

                    # Ensure equal length
                    min_len = min(len(data1), len(data2))
                    if min_len < 3:
                        continue

                    data1 = data1[:min_len]
                    data2 = data2[:min_len]

                    # Calculate correlation
                    correlation, p_value = stats.pearsonr(data1, data2)

                    if abs(correlation) >= threshold and p_value < 0.05:
                        correlations.append({
                            'metric1': metric1,
                            'metric2': metric2,
                            'correlation': correlation,
                            'p_value': p_value,
                            'strength': 'strong' if abs(correlation) > 0.8 else 'moderate',
                            'direction': 'positive' if correlation > 0 else 'negative'
                        })

        except Exception as e:
            self.logger.error(f"Correlation analysis failed: {e}")

        return correlations

    def analyze_performance_metrics(self, metrics: List[PerformanceMetric]) -> Dict[str, Any]:
        """Analyze performance metrics comprehensively"""
        if not metrics:
            return {}

        try:
            # Group metrics by category
            metrics_by_category = defaultdict(list)
            for metric in metrics:
                metrics_by_category[metric.category].append(metric)

            analysis_results = {}

            for category, category_metrics in metrics_by_category.items():
                values = [m.value for m in category_metrics]
                timestamps = [m.timestamp for m in category_metrics]
                quality_scores = [m.quality_score for m in category_metrics]

                # Basic statistics
                stats_analysis = {
                    'count': len(values),
                    'mean': np.mean(values),
                    'median': np.median(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'range': np.max(values) - np.min(values),
                    'coefficient_of_variation': np.std(values) / np.mean(values) if np.mean(values) != 0 else 0,
                    'average_quality': np.mean(quality_scores)
                }

                # Performance against targets
                target_analysis = self._analyze_target_performance(category_metrics)

                # Trend analysis
                trend = self.analyze_trend(values, timestamps)

                analysis_results[category] = {
                    'statistics': stats_analysis,
                    'target_performance': target_analysis,
                    'trend': asdict(trend),
                    'latest_value': values[-1] if values else 0,
                    'data_quality_score': np.mean(quality_scores)
                }

            return analysis_results

        except Exception as e:
            self.logger.error(f"Performance metrics analysis failed: {e}")
            return {}

    def _analyze_target_performance(self, metrics: List[PerformanceMetric]) -> Dict[str, Any]:
        """Analyze performance against targets"""
        target_metrics = [m for m in metrics if m.target_value is not None]

        if not target_metrics:
            return {'has_targets': False}

        performance_scores = []
        in_range_count = 0

        for metric in target_metrics:
            # Calculate performance score
            if metric.target_value != 0:
                error = abs(metric.value - metric.target_value) / abs(metric.target_value)
                score = max(0, 1 - error)  # Normalize to 0-1
                performance_scores.append(score)

            # Check if in acceptable range
            if metric.acceptable_range:
                min_val, max_val = metric.acceptable_range
                if min_val <= metric.value <= max_val:
                    in_range_count += 1

        return {
            'has_targets': True,
            'average_performance_score': np.mean(performance_scores) if performance_scores else 0,
            'in_range_percentage': (in_range_count / len(target_metrics)) * 100,
            'target_metrics_count': len(target_metrics)
        }

    def _empty_trend_analysis(self) -> TrendAnalysis:
        """Return empty trend analysis"""
        return TrendAnalysis(
            parameter="unknown",
            direction="stable",
            trend_strength=0.0,
            rate_of_change=0.0,
            prediction_horizon=0,
            predicted_values=[],
            confidence_interval=(0.0, 0.0),
            anomaly_score=0.0
        )


class PredictiveAnalyzer:
    """Predictive analytics and machine learning models"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.model_performance = {}

    def train_prediction_model(self, feature_data: Dict[str, List[float]],
                              target_data: List[float],
                              model_name: str) -> Dict[str, Any]:
        """Train prediction model"""
        try:
            # Prepare data
            features = []
            for timestamp_idx in range(len(target_data)):
                feature_vector = []
                for feature_name, feature_values in feature_data.items():
                    if timestamp_idx < len(feature_values):
                        feature_vector.append(feature_values[timestamp_idx])
                    else:
                        feature_vector.append(0.0)  # Fill missing values
                features.append(feature_vector)

            X = np.array(features)
            y = np.array(target_data)

            if len(X) < 10:  # Need minimum data for training
                return {'error': 'Insufficient data for training'}

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train_scaled, y_train)

            # Evaluate model
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # Store model and scaler
            self.models[model_name] = model
            self.scalers[model_name] = scaler
            self.model_performance[model_name] = {
                'mse': mse,
                'r2_score': r2,
                'feature_importance': model.feature_importances_.tolist(),
                'feature_names': list(feature_data.keys()),
                'training_size': len(X_train),
                'test_size': len(X_test)
            }

            return {
                'success': True,
                'model_name': model_name,
                'performance': self.model_performance[model_name],
                'training_completed': time.time()
            }

        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return {'error': str(e)}

    def predict(self, model_name: str, features: Dict[str, float],
                horizon: int = 1) -> Dict[str, Any]:
        """Make predictions using trained model"""
        try:
            if model_name not in self.models:
                return {'error': f'Model {model_name} not found'}

            model = self.models[model_name]
            scaler = self.scalers[model_name]

            # Prepare feature vector
            feature_vector = []
            for feature_name in self.model_performance[model_name]['feature_names']:
                feature_vector.append(features.get(feature_name, 0.0))

            X = np.array([feature_vector])
            X_scaled = scaler.transform(X)

            # Make prediction
            prediction = model.predict(X_scaled)[0]

            # Calculate prediction confidence (simplified)
            # Use model's prediction variance or ensemble std
            try:
                # For Random Forest, use prediction std across trees
                tree_predictions = [tree.predict(X_scaled)[0] for tree in model.estimators_]
                confidence = 1.0 - (np.std(tree_predictions) / np.mean(tree_predictions) if np.mean(tree_predictions) != 0 else 0)
                confidence = max(0, min(1, confidence))
            except:
                confidence = 0.8  # Default confidence

            return {
                'prediction': prediction,
                'confidence': confidence,
                'model_performance': self.model_performance[model_name],
                'prediction_time': time.time()
            }

        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return {'error': str(e)}

    def detect_anomalies(self, data: List[float], contamination: float = 0.1) -> Dict[str, Any]:
        """Detect anomalies using machine learning"""
        try:
            if len(data) < 10:
                return {'error': 'Insufficient data for anomaly detection'}

            # Reshape data for sklearn
            X = np.array(data).reshape(-1, 1)

            # Train isolation forest
            iso_forest = IsolationForest(contamination=contamination, random_state=42)
            anomaly_labels = iso_forest.fit_predict(X)
            anomaly_scores = iso_forest.score_samples(X)

            # Identify anomalies
            anomaly_indices = np.where(anomaly_labels == -1)[0]
            normal_indices = np.where(anomaly_labels == 1)[0]

            return {
                'anomaly_indices': anomaly_indices.tolist(),
                'normal_indices': normal_indices.tolist(),
                'anomaly_scores': anomaly_scores.tolist(),
                'anomaly_count': len(anomaly_indices),
                'anomaly_percentage': (len(anomaly_indices) / len(data)) * 100,
                'contamination_used': contamination
            }

        except Exception as e:
            self.logger.error(f"Anomaly detection failed: {e}")
            return {'error': str(e)}


class InsightGenerator:
    """Automated insight generation and recommendation system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.insight_rules = self._load_insight_rules()

    def _load_insight_rules(self) -> List[Dict[str, Any]]:
        """Load insight generation rules"""
        return [
            {
                'name': 'performance_degradation',
                'conditions': {
                    'trend_direction': 'decreasing',
                    'trend_strength': 0.7,
                    'performance_score': 0.8
                },
                'priority': InsightPriority.HIGH.value,
                'template': 'Performance degradation detected in {category}. {parameter} has decreased by {change_percentage:.1f}% over the last {time_period}.',
                'recommendations': [
                    'Investigate root cause of performance decline',
                    'Check system diagnostics for related issues',
                    'Consider preventive maintenance'
                ]
            },
            {
                'name': 'efficiency_improvement',
                'conditions': {
                    'trend_direction': 'increasing',
                    'performance_score': 0.95,
                    'anomaly_score': 0.1
                },
                'priority': InsightPriority.MEDIUM.value,
                'template': 'Efficiency improvement observed in {category}. {parameter} performance is exceeding targets.',
                'recommendations': [
                    'Document current operational parameters',
                    'Consider replicating conditions for other systems',
                    'Update performance baselines'
                ]
            },
            {
                'name': 'anomaly_pattern',
                'conditions': {
                    'anomaly_score': 0.8,
                    'correlation_strength': 0.6
                },
                'priority': InsightPriority.HIGH.value,
                'template': 'Anomalous pattern detected in {category}. Multiple parameters showing correlated deviations.',
                'recommendations': [
                    'Immediate investigation required',
                    'Check for external factors or system changes',
                    'Monitor related systems closely'
                ]
            },
            {
                'name': 'resource_optimization',
                'conditions': {
                    'efficiency_score': 0.6,
                    'resource_utilization': 0.9
                },
                'priority': InsightPriority.MEDIUM.value,
                'template': 'Resource optimization opportunity identified in {category}. Current utilization could be improved.',
                'recommendations': [
                    'Analyze resource allocation patterns',
                    'Consider load balancing adjustments',
                    'Implement efficiency improvements'
                ]
            },
            {
                'name': 'predictive_maintenance',
                'conditions': {
                    'trend_direction': 'decreasing',
                    'predicted_threshold_breach': True,
                    'time_to_threshold': 7200  # 2 hours
                },
                'priority': InsightPriority.CRITICAL.value,
                'template': 'Predictive maintenance alert for {category}. System may require intervention within {time_to_threshold_hours:.1f} hours.',
                'recommendations': [
                    'Schedule immediate maintenance inspection',
                    'Prepare backup systems if available',
                    'Monitor system closely until maintenance'
                ]
            }
        ]

    def generate_insights(self, analysis_results: Dict[str, Any],
                         spacecraft_id: str) -> List[Insight]:
        """Generate insights from analysis results"""
        insights = []

        try:
            for category, results in analysis_results.items():
                category_insights = self._generate_category_insights(
                    category, results, spacecraft_id
                )
                insights.extend(category_insights)

            # Sort by priority
            insights.sort(key=lambda x: x.priority, reverse=True)

        except Exception as e:
            self.logger.error(f"Insight generation failed: {e}")

        return insights

    def _generate_category_insights(self, category: str,
                                   results: Dict[str, Any],
                                   spacecraft_id: str) -> List[Insight]:
        """Generate insights for specific category"""
        insights = []

        try:
            stats = results.get('statistics', {})
            trend = results.get('trend', {})
            target_perf = results.get('target_performance', {})

            # Extract key metrics for rule evaluation
            context = {
                'category': category,
                'spacecraft_id': spacecraft_id,
                'trend_direction': trend.get('direction', 'stable'),
                'trend_strength': trend.get('trend_strength', 0),
                'anomaly_score': trend.get('anomaly_score', 0),
                'performance_score': target_perf.get('average_performance_score', 0),
                'data_quality': results.get('data_quality_score', 1.0),
                'coefficient_of_variation': stats.get('coefficient_of_variation', 0),
                'mean_value': stats.get('mean', 0),
                'latest_value': results.get('latest_value', 0)
            }

            # Apply insight rules
            for rule in self.insight_rules:
                if self._evaluate_rule_conditions(rule['conditions'], context):
                    insight = self._create_insight_from_rule(rule, context)
                    insights.append(insight)

        except Exception as e:
            self.logger.error(f"Category insight generation failed for {category}: {e}")

        return insights

    def _evaluate_rule_conditions(self, conditions: Dict[str, Any],
                                 context: Dict[str, Any]) -> bool:
        """Evaluate rule conditions against context"""
        for condition, threshold in conditions.items():
            context_value = context.get(condition, 0)

            if isinstance(threshold, (int, float)):
                if context_value < threshold:
                    return False
            elif isinstance(threshold, str):
                if context_value != threshold:
                    return False
            elif isinstance(threshold, bool):
                if bool(context_value) != threshold:
                    return False

        return True

    def _create_insight_from_rule(self, rule: Dict[str, Any],
                                 context: Dict[str, Any]) -> Insight:
        """Create insight from rule and context"""
        # Format message template
        message = rule['template'].format(**context)

        # Calculate additional context
        if context.get('trend_direction') in ['increasing', 'decreasing']:
            change_percentage = abs(context.get('trend_strength', 0)) * 100
            context['change_percentage'] = change_percentage
            context['time_period'] = 'analysis period'

        # Create insight
        insight = Insight(
            insight_id=f"insight_{int(time.time())}_{rule['name']}",
            timestamp=time.time(),
            priority=rule['priority'],
            category=context['category'],
            title=rule['name'].replace('_', ' ').title(),
            description=message,
            impact=self._assess_impact(rule['priority'], context),
            recommendations=rule.get('recommendations', []),
            supporting_data=context,
            confidence=min(1.0, context.get('data_quality', 1.0) * 0.9),
            expires_at=time.time() + 3600  # 1 hour expiry
        )

        return insight

    def _assess_impact(self, priority: int, context: Dict[str, Any]) -> str:
        """Assess impact level of insight"""
        if priority >= InsightPriority.CRITICAL.value:
            return "Critical impact on mission success and safety"
        elif priority >= InsightPriority.HIGH.value:
            return "High impact on operational efficiency"
        elif priority >= InsightPriority.MEDIUM.value:
            return "Moderate impact on performance"
        else:
            return "Low impact, informational"


class ReportGenerator:
    """Automated report generation system"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def generate_performance_report(self, analysis_results: Dict[str, Any],
                                   insights: List[Insight],
                                   spacecraft_id: str,
                                   time_range: Tuple[float, float]) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        try:
            start_time, end_time = time_range
            duration_hours = (end_time - start_time) / 3600

            report = {
                'report_id': f"perf_report_{int(time.time())}",
                'generated_at': time.time(),
                'spacecraft_id': spacecraft_id,
                'analysis_period': {
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_hours': duration_hours
                },
                'executive_summary': self._generate_executive_summary(
                    analysis_results, insights
                ),
                'performance_overview': self._generate_performance_overview(
                    analysis_results
                ),
                'key_insights': [asdict(insight) for insight in insights[:5]],
                'category_analysis': analysis_results,
                'recommendations': self._generate_recommendations(insights),
                'trend_analysis': self._generate_trend_summary(analysis_results),
                'risk_assessment': self._generate_risk_assessment(insights),
                'next_actions': self._generate_next_actions(insights)
            }

            return report

        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            return {'error': str(e)}

    def _generate_executive_summary(self, analysis_results: Dict[str, Any],
                                   insights: List[Insight]) -> Dict[str, Any]:
        """Generate executive summary"""
        try:
            # Overall performance score
            perf_scores = []
            for category, results in analysis_results.items():
                target_perf = results.get('target_performance', {})
                if target_perf.get('has_targets'):
                    perf_scores.append(target_perf.get('average_performance_score', 0))

            overall_performance = np.mean(perf_scores) if perf_scores else 0.5

            # Critical issues count
            critical_issues = len([i for i in insights if i.priority >= InsightPriority.CRITICAL.value])
            high_issues = len([i for i in insights if i.priority >= InsightPriority.HIGH.value])

            # Status assessment
            if critical_issues > 0:
                status = "Critical attention required"
                status_color = "red"
            elif high_issues > 0:
                status = "Action items identified"
                status_color = "orange"
            elif overall_performance > 0.8:
                status = "Performing well"
                status_color = "green"
            else:
                status = "Operating normally"
                status_color = "blue"

            return {
                'overall_performance_score': overall_performance,
                'performance_grade': self._score_to_grade(overall_performance),
                'status': status,
                'status_color': status_color,
                'critical_issues_count': critical_issues,
                'total_insights': len(insights),
                'categories_analyzed': len(analysis_results),
                'data_quality_average': np.mean([
                    results.get('data_quality_score', 1.0)
                    for results in analysis_results.values()
                ])
            }

        except Exception as e:
            self.logger.error(f"Executive summary generation failed: {e}")
            return {}

    def _generate_performance_overview(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate performance overview"""
        overview = {}

        for category, results in analysis_results.items():
            stats = results.get('statistics', {})
            trend = results.get('trend', {})

            overview[category] = {
                'current_value': results.get('latest_value', 0),
                'average_value': stats.get('mean', 0),
                'trend_direction': trend.get('direction', 'stable'),
                'stability_score': 1 - stats.get('coefficient_of_variation', 0),
                'data_points': stats.get('count', 0)
            }

        return overview

    def _generate_recommendations(self, insights: List[Insight]) -> List[Dict[str, Any]]:
        """Generate prioritized recommendations"""
        all_recommendations = []

        for insight in insights:
            for rec in insight.recommendations:
                all_recommendations.append({
                    'recommendation': rec,
                    'priority': insight.priority,
                    'category': insight.category,
                    'related_insight': insight.title
                })

        # Sort by priority and remove duplicates
        unique_recs = []
        seen_recs = set()

        for rec in sorted(all_recommendations, key=lambda x: x['priority'], reverse=True):
            if rec['recommendation'] not in seen_recs:
                unique_recs.append(rec)
                seen_recs.add(rec['recommendation'])

        return unique_recs[:10]  # Top 10 recommendations

    def _generate_trend_summary(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate trend summary"""
        trends = {
            'improving': [],
            'declining': [],
            'stable': [],
            'oscillating': []
        }

        for category, results in analysis_results.items():
            trend = results.get('trend', {})
            direction = trend.get('direction', 'stable')

            if direction == 'increasing':
                trends['improving'].append(category)
            elif direction == 'decreasing':
                trends['declining'].append(category)
            elif direction == 'oscillating':
                trends['oscillating'].append(category)
            else:
                trends['stable'].append(category)

        return trends

    def _generate_risk_assessment(self, insights: List[Insight]) -> Dict[str, Any]:
        """Generate risk assessment"""
        risk_levels = {
            'critical': len([i for i in insights if
