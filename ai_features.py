#!/usr/bin/env python3
"""
Advanced AI Features Module
Add intelligence to PPE detection system
"""

import datetime
from collections import defaultdict
from typing import Dict, List, Tuple
import statistics
import json

class WorkerProfile:
    """Build AI profile of each worker's safety behavior"""
    
    def __init__(self, worker_id: int, name: str = None):
        self.worker_id = worker_id
        self.name = name or f"Worker {worker_id}"
        self.employee_id = None
        self.phone = None
        self.photo = None
        self.department = None
        self.role = None
        self.violations = []  # List of violation timestamps
        self.compliant_frames = 0
        self.total_frames = 0
        self.last_violation_time = None
        self.compliance_history = []  # Hourly compliance %
        self.violation_seconds = 0.0
        self.last_update_time = None
        self.last_status = None
        self.last_snapshot_time = None

    def set_employee(self, employee: dict):
        """Attach employee metadata to this worker profile."""
        if not employee:
            return
        self.employee_id = str(employee.get("id"))
        self.name = employee.get("name", self.name)
        self.phone = employee.get("phone")
        self.photo = employee.get("photo")
        self.department = employee.get("department")
        self.role = employee.get("role")

    def update_violation_duration(self, is_violation: bool, now: datetime.datetime = None):
        """Accumulate total violation time in seconds."""
        now = now or datetime.datetime.now()
        if self.last_update_time is None:
            self.last_update_time = now
            self.last_status = "VIOLATION" if is_violation else "SAFE"
            return
        delta = (now - self.last_update_time).total_seconds()
        if self.last_status == "VIOLATION":
            self.violation_seconds += max(0.0, delta)
        self.last_update_time = now
        self.last_status = "VIOLATION" if is_violation else "SAFE"
        
    def add_violation(self):
        """Record a violation"""
        self.violations.append(datetime.datetime.now())
        self.last_violation_time = datetime.datetime.now()
    
    def add_compliant_frame(self):
        """Record a frame where worker is compliant"""
        self.compliant_frames += 1
        self.total_frames += 1
    
    def add_non_compliant_frame(self):
        """Record a frame where worker is non-compliant"""
        self.total_frames += 1
    
    @property
    def compliance_rate(self) -> float:
        """Return compliance percentage (0-100)"""
        if self.total_frames == 0:
            return 100.0
        return (self.compliant_frames / self.total_frames) * 100
    
    @property
    def violation_count_last_hour(self) -> int:
        """Count violations in last hour"""
        now = datetime.datetime.now()
        one_hour_ago = now - datetime.timedelta(hours=1)
        return sum(1 for v in self.violations if v > one_hour_ago)
    
    @property
    def violation_trend(self) -> str:
        """Determine if violations are increasing, decreasing, or stable"""
        if len(self.compliance_history) < 2:
            return "STABLE"
        
        recent = self.compliance_history[-3:]  # Last 3 hours
        if len(recent) < 2:
            return "STABLE"
        
        trend = recent[-1] - recent[-2]
        if trend < -5:
            return "ESCALATING"
        elif trend > 5:
            return "IMPROVING"
        else:
            return "STABLE"


class RiskScorer:
    """Calculate risk scores using AI logic"""
    
    @staticmethod
    def calculate_risk_score(profile: WorkerProfile) -> float:
        """
        Calculate 0-100 risk score based on:
        - Compliance history
        - Recent violations
        - Violation trends
        
        Returns: Float 0-100
        """
        compliance = profile.compliance_rate
        
        # Base risk from compliance
        risk = 100 - compliance
        
        # Factor in recent violations (escalation)
        recent_violations = profile.violation_count_last_hour
        if recent_violations > 3:
            risk += 20
        elif recent_violations > 1:
            risk += 10
        
        # Factor in trend (if escalating, increase risk)
        if profile.violation_trend == "ESCALATING":
            risk += 25
        elif profile.violation_trend == "IMPROVING":
            risk -= 10
        
        # Cap at 0-100
        return max(0, min(100, risk))
    
    @staticmethod
    def get_risk_label(score: float) -> str:
        """Convert risk score to label"""
        if score < 20:
            return "🟢 SAFE"
        elif score < 40:
            return "🟡 CAUTION"
        elif score < 60:
            return "🟠 WARNING"
        elif score < 80:
            return "🔴 CRITICAL"
        else:
            return "🔴🔴 EMERGENCY"


class AnomalyDetector:
    """Detect unusual safety patterns"""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size  # minutes
        self.worker_patterns = defaultdict(list)  # worker_id -> compliance history
    
    def detect_anomaly(self, profile: WorkerProfile) -> Tuple[bool, str]:
        """
        Detect if worker's behavior is unusual
        
        Returns: (is_anomaly: bool, reason: str)
        """
        worker_id = profile.worker_id
        current_compliance = profile.compliance_rate
        
        # Not enough history
        if len(self.worker_patterns[worker_id]) < 5:
            self.worker_patterns[worker_id].append(current_compliance)
            return False, "Insufficient history"
        
        # Calculate statistics
        history = self.worker_patterns[worker_id][-10:]  # Last 10 readings
        mean = statistics.mean(history)
        stdev = statistics.stdev(history) if len(history) > 1 else 1
        
        # Z-score: how many standard deviations away from mean
        if stdev == 0:
            return False, "No variation"
        
        z_score = abs((current_compliance - mean) / stdev)
        
        # Anomaly if > 2 standard deviations away
        if z_score > 2:
            if current_compliance < mean:
                reason = f"Compliance DROPPED from {mean:.0f}% to {current_compliance:.0f}% (unusual!)"
            else:
                reason = f"Compliance IMPROVED from {mean:.0f}% to {current_compliance:.0f}% (unusual!)"
            return True, reason
        
        self.worker_patterns[worker_id].append(current_compliance)
        return False, "Normal variation"


class SmartAlert:
    """Generate context-aware alerts"""
    
    @staticmethod
    def generate_alert(
        worker_id: int,
        risk_score: float,
        anomaly: bool,
        is_first_violation: bool,
        zone: str = None
    ) -> Dict:
        """
        Generate smart alert with context
        
        Returns: {
            'severity': 'CRITICAL' | 'WARNING' | 'INFO',
            'message': str,
            'action': str
        }
        """
        
        # Contextual severity
        if is_first_violation and risk_score > 70:
            # NEW worker with high risk = CRITICAL
            severity = "CRITICAL"
            message = f"⚠️ CRITICAL: Worker {worker_id} first violation! Immediate supervision needed."
            action = "IMMEDIATE_ALERT"
        
        elif anomaly:
            # Behavior change = WARNING
            severity = "WARNING"
            message = f"⚠️ WARNING: Worker {worker_id} showing unusual behavior pattern"
            action = "MANAGER_REVIEW"
        
        elif risk_score > 80:
            severity = "CRITICAL"
            message = f"🔴 CRITICAL: Worker {worker_id} risk at {risk_score:.0f}%"
            action = "IMMEDIATE_ALERT"
        
        elif risk_score > 60:
            severity = "WARNING"
            message = f"⚠️ WARNING: Worker {worker_id} risk at {risk_score:.0f}%"
            action = "MONITOR"
        
        else:
            severity = "INFO"
            message = f"ℹ️ INFO: Worker {worker_id} logged (low risk)"
            action = "LOG_ONLY"
        
        if zone:
            message += f" in {zone}"
        
        return {
            'worker_id': worker_id,
            'severity': severity,
            'message': message,
            'action': action,
            'risk_score': risk_score,
            'timestamp': datetime.datetime.now().isoformat()
        }


class SafetyReport:
    """Generate AI safety intelligence reports"""
    
    @staticmethod
    def generate_daily_report(workers: Dict[int, WorkerProfile], violations_by_zone: Dict[str, int]) -> str:
        """
        Generate daily safety intelligence report
        """
        report = []
        report.append("=" * 70)
        report.append("🤖 DAILY SAFETY INTELLIGENCE REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Overall metrics
        total_compliance = statistics.mean([w.compliance_rate for w in workers.values()])
        total_violations = sum(len(w.violations) for w in workers.values())
        
        report.append("📊 KEY METRICS:")
        report.append(f"  • Overall Compliance: {total_compliance:.1f}%")
        report.append(f"  • Total Violations: {total_violations}")
        report.append(f"  • Workers Tracked: {len(workers)}")
        report.append("")
        
        # Best and worst workers
        compliant_workers = sorted(workers.values(), key=lambda w: w.compliance_rate, reverse=True)
        report.append("👥 WORKER INSIGHTS:")
        report.append(f"  ✅ Top Performer: {compliant_workers[0].name} ({compliant_workers[0].compliance_rate:.0f}%)")
        if len(compliant_workers) > 1:
            report.append(f"  ⚠️ Needs Training: {compliant_workers[-1].name} ({compliant_workers[-1].compliance_rate:.0f}%)")
        report.append("")
        
        # Zone analysis
        report.append("📍 ZONE ANALYSIS:")
        for zone, count in sorted(violations_by_zone.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                report.append(f"  • {zone}: {count} violations (HIGH RISK)")
            else:
                report.append(f"  • {zone}: Safe")
        report.append("")
        
        # AI Recommendations
        report.append("🤖 AI RECOMMENDATIONS:")
        if total_compliance < 80:
            report.append("  1. Update safety training (overall compliance below 80%)")
        if compliant_workers[-1].compliance_rate < 50:
            report.append(f"  2. Schedule mandatory retraining for {compliant_workers[-1].name}")
        
        worst_zone = max(violations_by_zone.items(), key=lambda x: x[1])
        if worst_zone[1] > 0:
            report.append(f"  3. Increase signage and supervision in {worst_zone[0]}")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)


if __name__ == "__main__":
    # Example usage
    print("Advanced AI Features Module loaded successfully!")
    
    # Create sample worker profiles
    worker1 = WorkerProfile(42, "John")
    worker2 = WorkerProfile(7, "Mike")
    
    # Simulate some data
    for _ in range(95):
        worker1.add_compliant_frame()
    for _ in range(5):
        worker1.add_non_compliant_frame()
    
    for _ in range(30):
        worker2.add_compliant_frame()
    for _ in range(70):
        worker2.add_non_compliant_frame()
    
    # Calculate scores
    score1 = RiskScorer.calculate_risk_score(worker1)
    score2 = RiskScorer.calculate_risk_score(worker2)
    
    print(f"\n{worker1.name}: {score1:.0f}% Risk ({RiskScorer.get_risk_label(score1)})")
    print(f"{worker2.name}: {score2:.0f}% Risk ({RiskScorer.get_risk_label(score2)})")
    
    # Generate alerts
    alert1 = SmartAlert.generate_alert(42, score1, anomaly=False, is_first_violation=False)
    alert2 = SmartAlert.generate_alert(7, score2, anomaly=False, is_first_violation=True, zone="Zone 3")
    
    print(f"\n{alert1['message']}")
    print(f"{alert2['message']}")
