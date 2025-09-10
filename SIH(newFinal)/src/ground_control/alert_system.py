"""
NEW PHASE 3 - Ground Control Alert System
Comprehensive alert processing, notification, and escalation system for spacecraft operations.

This module provides advanced alert management capabilities including real-time alert
processing, severity-based escalation, notification distribution, and alert correlation
for mission-critical spacecraft docking operations.
"""

import asyncio
import json
import logging
import time
import threading
import smtplib
import requests
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple, Union, Set
from dataclasses import dataclass, asdict, field
from enum import Enum
from collections import deque, defaultdict
import uuid
import queue
import sqlite3
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
import websockets
import ssl
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path


class AlertSeverity(Enum):
    """Alert severity levels"""
    INFO = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    CRITICAL = 5
    EMERGENCY = 6


class AlertCategory(Enum):
    """Alert categories"""
    SYSTEM = "system"
    NAVIGATION = "navigation"
    PROPULSION = "propulsion"
    COMMUNICATION = "communication"
    POWER = "power"
    THERMAL = "thermal"
    GUIDANCE = "guidance"
    SAFETY = "safety"
    MISSION = "mission"
    PERFORMANCE = "performance"


class AlertStatus(Enum):
    """Alert processing status"""
    NEW = "new"
    ACKNOWLEDGED = "acknowledged"
    INVESTIGATING = "investigating"
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    SUPPRESSED = "suppressed"
    EXPIRED = "expired"


class NotificationMethod(Enum):
    """Notification delivery methods"""
    EMAIL = "email"
    SMS = "sms"
    WEBHOOK = "webhook"
    SLACK = "slack"
    CONSOLE = "console"
    AUDIO = "audio"
    DASHBOARD = "dashboard"


class EscalationLevel(Enum):
    """Alert escalation levels"""
    OPERATOR = 1
    SUPERVISOR = 2
    MISSION_DIRECTOR = 3
    FLIGHT_DIRECTOR = 4
    EMERGENCY_TEAM = 5


@dataclass
class Alert:
    """Alert data structure"""
    alert_id: str
    timestamp: float
    spacecraft_id: str
    category: str
    severity: int
    title: str
    message: str
    source: str = "unknown"
    parameter: Optional[str] = None
    value: Optional[Any] = None
    threshold: Optional[Any] = None
    unit: str = ""
    location: Optional[str] = None

    # Processing info
    status: str = AlertStatus.NEW.value
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[float] = None
    resolved_by: Optional[str] = None
    resolved_at: Optional[float] = None
    escalation_level: int = EscalationLevel.OPERATOR.value

    # Correlation and context
    correlation_id: Optional[str] = None
    parent_alert_id: Optional[str] = None
    related_alerts: List[str] = field(default_factory=list)
    context_data: Dict[str, Any] = field(default_factory=dict)

    # Notification tracking
    notifications_sent: List[Dict[str, Any]] = field(default_factory=list)
    last_notification: Optional[float] = None
    notification_count: int = 0

    # Expiration and suppression
    expires_at: Optional[float] = None
    suppressed_until: Optional[float] = None
    auto_resolve: bool = False


@dataclass
class NotificationRule:
    """Notification rule configuration"""
    rule_id: str
    name: str
    conditions: Dict[str, Any]  # Conditions for triggering notification
    methods: List[str]  # Notification methods to use
    recipients: List[str]  # Recipients for notifications
    severity_threshold: int = AlertSeverity.INFO.value
    categories: List[str] = field(default_factory=list)
    spacecraft_filter: List[str] = field(default_factory=list)
    time_restrictions: Optional[Dict[str, Any]] = None
    rate_limit: Optional[Dict[str, int]] = None  # Max notifications per time period
    template: Optional[str] = None
    enabled: bool = True


@dataclass
class EscalationRule:
    """Alert escalation rule configuration"""
    rule_id: str
    name: str
    conditions: Dict[str, Any]
    escalation_delay: float  # Seconds before escalation
    target_level: int
    actions: List[str]  # Actions to take on escalation
    enabled: bool = True


class AlertCorrelator:
    """Alert correlation and pattern recognition system"""

    def __init__(self, correlation_window: float = 300):
        self.correlation_window = correlation_window
        self.correlation_rules = {}
        self.active_correlations = {}
        self.logger = logging.getLogger(__name__)

        self._load_correlation_rules()

    def _load_correlation_rules(self):
        """Load alert correlation rules"""
        self.correlation_rules = {
            'system_cascade': {
                'pattern': ['power', 'communication', 'navigation'],
                'time_window': 60,
                'severity_escalation': 2,
                'correlation_message': 'System cascade failure detected'
            },
            'thruster_anomaly': {
                'pattern': ['propulsion', 'navigation', 'guidance'],
                'time_window': 30,
                'severity_escalation': 1,
                'correlation_message': 'Thruster system anomaly pattern'
            },
            'thermal_overload': {
                'pattern': ['thermal', 'power', 'system'],
                'time_window': 120,
                'severity_escalation': 2,
                'correlation_message': 'Thermal overload sequence detected'
            }
        }

    def correlate_alerts(self, new_alert: Alert, recent_alerts: List[Alert]) -> Optional[str]:
        """Correlate new alert with recent alerts"""
        try:
            current_time = new_alert.timestamp

            # Filter recent alerts within correlation window
            relevant_alerts = [
                alert for alert in recent_alerts
                if current_time - alert.timestamp <= self.correlation_window
            ]

            # Check correlation rules
            for rule_name, rule in self.correlation_rules.items():
                correlation_id = self._check_correlation_pattern(
                    new_alert, relevant_alerts, rule
                )
                if correlation_id:
                    self.logger.info(f"Alert correlation detected: {rule_name}")
                    return correlation_id

            return None

        except Exception as e:
            self.logger.error(f"Alert correlation error: {e}")
            return None

    def _check_correlation_pattern(self, new_alert: Alert,
                                 recent_alerts: List[Alert],
                                 rule: Dict[str, Any]) -> Optional[str]:
        """Check if alerts match a correlation pattern"""
        pattern = rule['pattern']
        time_window = rule['time_window']

        # Check if new alert category is in pattern
        if new_alert.category not in pattern:
            return None

        # Count categories in recent alerts
        category_counts = defaultdict(int)
        category_counts[new_alert.category] += 1

        for alert in recent_alerts:
            if new_alert.timestamp - alert.timestamp <= time_window:
                if alert.category in pattern:
                    category_counts[alert.category] += 1

        # Check if pattern is satisfied
        pattern_matched = all(category_counts[cat] > 0 for cat in pattern)

        if pattern_matched:
            # Generate correlation ID
            correlation_id = f"CORR_{rule.get('name', 'unknown')}_{int(new_alert.timestamp)}"

            # Store correlation info
            self.active_correlations[correlation_id] = {
                'rule_name': rule,
                'alerts': [new_alert.alert_id] + [a.alert_id for a in recent_alerts
                                                 if a.category in pattern],
                'created_at': new_alert.timestamp,
                'message': rule.get('correlation_message', 'Alert correlation detected')
            }

            return correlation_id

        return None


class NotificationProcessor:
    """Notification processing and delivery system"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._default_config()
        self.logger = logging.getLogger(__name__)
        self.notification_queue = queue.Queue(maxsize=10000)
        self.rate_limiters = defaultdict(lambda: {'count': 0, 'reset_time': 0})

        # Notification handlers
        self.handlers = {
            NotificationMethod.EMAIL.value: self._send_email,
            NotificationMethod.SMS.value: self._send_sms,
            NotificationMethod.WEBHOOK.value: self._send_webhook,
            NotificationMethod.SLACK.value: self._send_slack,
            NotificationMethod.CONSOLE.value: self._send_console,
            NotificationMethod.DASHBOARD.value: self._send_dashboard,
        }

        # Start processing thread
        self._start_notification_processor()

    def _default_config(self) -> Dict[str, Any]:
        """Default notification configuration"""
        return {
            'email': {
                'smtp_server': 'localhost',
                'smtp_port': 587,
                'username': '',
                'password': '',
                'from_address': 'ground-control@spacecraft.mission',
                'use_tls': True
            },
            'sms': {
                'api_key': '',
                'service_url': '',
                'sender': 'SpacecraftControl'
            },
            'webhook': {
                'default_url': '',
                'timeout': 30,
                'retry_attempts': 3
            },
            'slack': {
                'webhook_url': '',
                'channel': '#spacecraft-alerts',
                'username': 'Ground Control Bot'
            },
            'rate_limits': {
                'email': {'max_count': 10, 'time_window': 3600},
                'sms': {'max_count': 5, 'time_window': 3600},
                'webhook': {'max_count': 100, 'time_window': 3600}
            }
        }

    def _start_notification_processor(self):
        """Start notification processing thread"""
        processor_thread = threading.Thread(
            target=self._notification_processor_loop,
            name="NotificationProcessor",
            daemon=True
        )
        processor_thread.start()

    def _notification_processor_loop(self):
        """Main notification processing loop"""
        while True:
            try:
                notification = self.notification_queue.get(timeout=1.0)
                self._process_notification(notification)
                self.notification_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Notification processing error: {e}")

    def send_notification(self, alert: Alert, method: str, recipients: List[str],
                         template: Optional[str] = None):
        """Queue notification for sending"""
        notification = {
            'alert': alert,
            'method': method,
            'recipients': recipients,
            'template': template,
            'timestamp': time.time()
        }

        try:
            self.notification_queue.put(notification, block=False)
        except queue.Full:
            self.logger.error("Notification queue full, dropping notification")

    def _process_notification(self, notification: Dict[str, Any]):
        """Process individual notification"""
        method = notification['method']

        # Check rate limits
        if not self._check_rate_limit(method):
            self.logger.warning(f"Rate limit exceeded for {method}")
            return

        # Get handler
        handler = self.handlers.get(method)
        if not handler:
            self.logger.error(f"Unknown notification method: {method}")
            return

        # Send notification
        try:
            success = handler(notification)
            if success:
                self.logger.info(f"Notification sent via {method}")
                self._update_rate_limit(method)
            else:
                self.logger.error(f"Failed to send notification via {method}")
        except Exception as e:
            self.logger.error(f"Notification handler error for {method}: {e}")

    def _check_rate_limit(self, method: str) -> bool:
        """Check if rate limit allows sending"""
        rate_config = self.config['rate_limits'].get(method)
        if not rate_config:
            return True

        limiter = self.rate_limiters[method]
        current_time = time.time()

        # Reset counter if time window passed
        if current_time >= limiter['reset_time']:
            limiter['count'] = 0
            limiter['reset_time'] = current_time + rate_config['time_window']

        return limiter['count'] < rate_config['max_count']

    def _update_rate_limit(self, method: str):
        """Update rate limit counter"""
        self.rate_limiters[method]['count'] += 1

    def _send_email(self, notification: Dict[str, Any]) -> bool:
        """Send email notification"""
        try:
            alert = notification['alert']
            recipients = notification['recipients']

            # Create email message
            msg = MimeMultipart()
            msg['From'] = self.config['email']['from_address']
            msg['To'] = ', '.join(recipients)
            msg['Subject'] = f"[{alert.severity}] {alert.title} - {alert.spacecraft_id}"

            # Email body
            body = self._format_email_body(alert)
            msg.attach(MimeText(body, 'html'))

            # Send email
            server = smtplib.SMTP(
                self.config['email']['smtp_server'],
                self.config['email']['smtp_port']
            )

            if self.config['email']['use_tls']:
                server.starttls()

            if self.config['email']['username']:
                server.login(
                    self.config['email']['username'],
                    self.config['email']['password']
                )

            server.send_message(msg)
            server.quit()

            return True

        except Exception as e:
            self.logger.error(f"Email sending error: {e}")
            return False

    def _send_sms(self, notification: Dict[str, Any]) -> bool:
        """Send SMS notification"""
        try:
            alert = notification['alert']
            recipients = notification['recipients']

            message = f"[{alert.severity}] {alert.spacecraft_id}: {alert.title}"

            # SMS sending implementation would go here
            # This is a placeholder
            self.logger.info(f"SMS would be sent to {recipients}: {message}")
            return True

        except Exception as e:
            self.logger.error(f"SMS sending error: {e}")
            return False

    def _send_webhook(self, notification: Dict[str, Any]) -> bool:
        """Send webhook notification"""
        try:
            alert = notification['alert']

            payload = {
                'alert_id': alert.alert_id,
                'timestamp': alert.timestamp,
                'spacecraft_id': alert.spacecraft_id,
                'severity': alert.severity,
                'title': alert.title,
                'message': alert.message,
                'category': alert.category,
                'status': alert.status
            }

            url = self.config['webhook']['default_url']
            if not url:
                return False

            response = requests.post(
                url,
                json=payload,
                timeout=self.config['webhook']['timeout']
            )

            return response.status_code == 200

        except Exception as e:
            self.logger.error(f"Webhook sending error: {e}")
            return False

    def _send_slack(self, notification: Dict[str, Any]) -> bool:
        """Send Slack notification"""
        try:
            alert = notification['alert']

            severity_colors = {
                1: "#36a64f",  # Info - green
                2: "#ffeb3b",  # Low - yellow
                3: "#ff9800",  # Medium - orange
                4: "#f44336",  # High - red
                5: "#9c27b0",  # Critical - purple
                6: "#000000"   # Emergency - black
            }

            payload = {
                'channel': self.config['slack']['channel'],
                'username': self.config['slack']['username'],
                'attachments': [{
                    'color': severity_colors.get(alert.severity, "#36a64f"),
                    'title': f"{alert.title} - {alert.spacecraft_id}",
                    'text': alert.message,
                    'fields': [
                        {'title': 'Severity', 'value': str(alert.severity), 'short': True},
                        {'title': 'Category', 'value': alert.category, 'short': True},
                        {'title': 'Time', 'value': datetime.fromtimestamp(alert.timestamp).isoformat(), 'short': True},
                        {'title': 'Source', 'value': alert.source, 'short': True}
                    ]
                }]
            }

            response = requests.post(
                self.config['slack']['webhook_url'],
                json=payload,
                timeout=30
            )

            return response.status_code == 200

        except Exception as e:
            self.logger.error(f"Slack sending error: {e}")
            return False

    def _send_console(self, notification: Dict[str, Any]) -> bool:
        """Send console notification"""
        try:
            alert = notification['alert']
            timestamp = datetime.fromtimestamp(alert.timestamp).isoformat()
            print(f"\n🚨 ALERT [{timestamp}] 🚨")
            print(f"Spacecraft: {alert.spacecraft_id}")
            print(f"Severity: {alert.severity} | Category: {alert.category}")
            print(f"Title: {alert.title}")
            print(f"Message: {alert.message}")
            print("-" * 60)
            return True
        except Exception as e:
            self.logger.error(f"Console notification error: {e}")
            return False

    def _send_dashboard(self, notification: Dict[str, Any]) -> bool:
        """Send dashboard notification (WebSocket)"""
        try:
            alert = notification['alert']

            # Dashboard notification would be sent via WebSocket
            # This is a placeholder for the actual implementation
            dashboard_data = {
                'type': 'alert_notification',
                'alert': asdict(alert),
                'timestamp': time.time()
            }

            self.logger.info(f"Dashboard notification: {alert.alert_id}")
            return True

        except Exception as e:
            self.logger.error(f"Dashboard notification error: {e}")
            return False

    def _format_email_body(self, alert: Alert) -> str:
        """Format email body for alert"""
        timestamp = datetime.fromtimestamp(alert.timestamp).isoformat()

        severity_colors = {
            1: "#28a745", 2: "#ffc107", 3: "#fd7e14",
            4: "#dc3545", 5: "#6610f2", 6: "#000000"
        }

        color = severity_colors.get(alert.severity, "#28a745")

        return f"""
        <html>
        <body>
            <div style="font-family: Arial, sans-serif; max-width: 600px;">
                <div style="background-color: {color}; color: white; padding: 20px; border-radius: 5px;">
                    <h2>🚨 Spacecraft Alert - Level {alert.severity}</h2>
                </div>

                <div style="padding: 20px; border: 1px solid #ddd; border-radius: 5px; margin-top: 10px;">
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr><td style="font-weight: bold; padding: 5px;">Spacecraft:</td><td style="padding: 5px;">{alert.spacecraft_id}</td></tr>
                        <tr><td style="font-weight: bold; padding: 5px;">Time:</td><td style="padding: 5px;">{timestamp}</td></tr>
                        <tr><td style="font-weight: bold; padding: 5px;">Category:</td><td style="padding: 5px;">{alert.category}</td></tr>
                        <tr><td style="font-weight: bold; padding: 5px;">Source:</td><td style="padding: 5px;">{alert.source}</td></tr>
                        <tr><td style="font-weight: bold; padding: 5px;">Status:</td><td style="padding: 5px;">{alert.status}</td></tr>
                    </table>

                    <h3 style="color: {color};">{alert.title}</h3>
                    <p style="background-color: #f8f9fa; padding: 15px; border-radius: 5px;">
                        {alert.message}
                    </p>

                    {f'<p><strong>Parameter:</strong> {alert.parameter} = {alert.value} {alert.unit}</p>' if alert.parameter else ''}
                    {f'<p><strong>Threshold:</strong> {alert.threshold}</p>' if alert.threshold else ''}

                    <hr style="margin: 20px 0;">
                    <small style="color: #666;">
                        Alert ID: {alert.alert_id}<br>
                        This is an automated message from the Spacecraft Ground Control System.
                    </small>
                </div>
            </div>
        </body>
        </html>
        """


class AlertEscalationManager:
    """Alert escalation and workflow management"""

    def __init__(self, escalation_rules: List[EscalationRule] = None):
        self.escalation_rules = escalation_rules or self._default_escalation_rules()
        self.escalation_timers = {}
        self.logger = logging.getLogger(__name__)

        # Start escalation monitoring thread
        self._start_escalation_monitor()

    def _default_escalation_rules(self) -> List[EscalationRule]:
        """Default escalation rules"""
        return [
            EscalationRule(
                rule_id="critical_unack",
                name="Critical Alert Unacknowledged",
                conditions={'severity': 5, 'status': 'new'},
                escalation_delay=300,  # 5 minutes
                target_level=EscalationLevel.MISSION_DIRECTOR.value,
                actions=['notify_supervisor', 'page_on_call'],
                enabled=True
            ),
            EscalationRule(
                rule_id="emergency_immediate",
                name="Emergency Alert Immediate Escalation",
                conditions={'severity': 6},
                escalation_delay=0,  # Immediate
                target_level=EscalationLevel.EMERGENCY_TEAM.value,
                actions=['notify_all', 'activate_emergency_protocol'],
                enabled=True
            ),
            EscalationRule(
                rule_id="high_severity_delay",
                name="High Severity Escalation",
                conditions={'severity': 4, 'status': 'new'},
                escalation_delay=900,  # 15 minutes
                target_level=EscalationLevel.SUPERVISOR.value,
                actions=['notify_supervisor'],
                enabled=True
            )
        ]

    def _start_escalation_monitor(self):
        """Start escalation monitoring thread"""
        monitor_thread = threading.Thread(
            target=self._escalation_monitor_loop,
            name="EscalationMonitor",
            daemon=True
        )
        monitor_thread.start()

    def _escalation_monitor_loop(self):
        """Monitor alerts for escalation"""
        while True:
            try:
                current_time = time.time()
                escalations_to_process = []

                # Check escalation timers
                for alert_id, timer_info in list(self.escalation_timers.items()):
                    if current_time >= timer_info['escalate_at']:
                        escalations_to_process.append((alert_id, timer_info))
                        del self.escalation_timers[alert_id]

                # Process escalations
                for alert_id, timer_info in escalations_to_process:
                    self._process_escalation(alert_id, timer_info['rule'])

                time.sleep(30)  # Check every 30 seconds

            except Exception as e:
                self.logger.error(f"Escalation monitor error: {e}")
                time.sleep(30)

    def add_alert_for_escalation(self, alert: Alert):
        """Add alert to escalation monitoring"""
        for rule in self.escalation_rules:
            if not rule.enabled:
                continue

            if self._check_escalation_conditions(alert, rule.conditions):
                escalate_at = alert.timestamp + rule.escalation_delay

                self.escalation_timers[alert.alert_id] = {
                    'rule': rule,
                    'escalate_at': escalate_at,
                    'alert': alert
                }

                self.logger.info(f"Alert {alert.alert_id} scheduled for escalation at {datetime.fromtimestamp(escalate_at)}")
                break

    def remove_alert_from_escalation(self, alert_id: str):
        """Remove alert from escalation monitoring (e.g., when acknowledged)"""
        if alert_id in self.escalation_timers:
            del self.escalation_timers[alert_id]
            self.logger.info(f"Alert {alert_id} removed from escalation")

    def _check_escalation_conditions(self, alert: Alert, conditions: Dict[str, Any]) -> bool:
        """Check if alert meets escalation conditions"""
        for condition, value in conditions.items():
            if condition == 'severity' and alert.severity != value:
                return False
            elif condition == 'status' and alert.status != value:
                return False
            elif condition == 'category' and alert.category != value:
                return False
            elif condition == 'spacecraft_id' and alert.spacecraft_id not in value:
                return False

        return True

    def _process_escalation(self, alert_id: str, rule: EscalationRule):
        """Process alert escalation"""
        self.logger.warning(f"Escalating alert {alert_id} using rule {rule.name}")

        # Execute escalation actions
        for action in rule.actions:
            try:
                self._execute_escalation_action(alert_id, action, rule)
            except Exception as e:
                self.logger.error(f"Escalation action '{action}' failed: {e}")

    def _execute_escalation_action(self, alert_id: str, action: str, rule: EscalationRule):
        """Execute specific escalation action"""
        if action == 'notify_supervisor':
            self.logger.info(f"Notifying supervisor for alert {alert_id}")
            # Implementation for supervisor notification

        elif action == 'notify_all':
            self.logger.info(f"Notifying all personnel for alert {alert_id}")
            # Implementation for all-hands notification

        elif action == 'page_on_call':
            self.logger.info(f"Paging on-call personnel for alert {alert_id}")
            # Implementation for on-call paging

        elif action == 'activate_emergency_protocol':
            self.logger.critical(f"Activating emergency protocol for alert {alert_id}")
            # Implementation for emergency protocol activation

        else:
            self.logger.warning(f"Unknown escalation action: {action}")


class GroundControlAlertSystem:
    """Main ground control alert system"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._default_config()
        self.logger = logging.getLogger(__name__)

        # Initialize subsystems
        self.correlator = AlertCorrelator(self.config['correlation_window'])
        self.notification_processor = NotificationProcessor(self.config['notifications'])
        self.escalation_manager = AlertEscalationManager()

        # Alert storage and tracking
        self.active_alerts = {}  # alert_id -> Alert
        self.alert_history = deque(maxlen=self.config['max_history'])
        self.alert_queue = queue.Queue(maxsize=10000)

        # Notification rules
        self.notification_rules = self._load_notification_rules()

        # Statistics
        self.stats = {
            'total_alerts': 0,
            'alerts_by_severity': defaultdict(int),
            'alerts_by_category': defaultdict(int),
            'acknowledged_alerts': 0,
            'resolved_alerts': 0,
            'escalated_alerts': 0,
            'suppressed_alerts': 0
        }

        # Database for persistence
        self.db_connection = None
        self._init_database()

        # Start processing threads
        self._start_alert_processor()

        # Callbacks
        self.alert_callbacks = []

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'max_history': 50000,
            'correlation_window': 300,
            'auto_acknowledge_timeout': 3600,
            'alert_expiry_timeout': 86400,
            'database_path': 'alerts.db',
            'enable_persistence': True,
            'notifications': {},
            'processing_threads': 2
        }

    def _init_database(self):
        """Initialize alert database"""
        if not self.config['enable_persistence']:
            return

        try:
            self.db_connection = sqlite3.connect(
                self.config['database_path'],
                check_same_thread=False
            )

            cursor = self.db_connection.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    spacecraft_id TEXT,
                    category TEXT,
                    severity INTEGER,
                    title TEXT,
                    message TEXT,
                    source TEXT,
                    parameter TEXT,
                    value TEXT,
                    threshold TEXT,
                    status TEXT,
                    acknowledged_by TEXT,
                    acknowledged_at REAL,
                    resolved_by TEXT,
                    resolved_at REAL,
                    escalation_level INTEGER,
                    correlation_id TEXT,
                    context_data TEXT,
                    created_at REAL,
                    updated_at REAL
                )
            ''')

            self.db_connection.commit()

        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")
            self.db_connection = None

    def _load_notification_rules(self) -> List[NotificationRule]:
        """Load notification rules"""
        return [
            NotificationRule(
                rule_id="emergency_all",
                name="Emergency Alert - Notify All",
                conditions={'severity': 6},
                methods=['email', 'sms', 'slack', 'console'],
                recipients=['all@spacecraft.mission'],
                severity_threshold=6
            ),
            NotificationRule
