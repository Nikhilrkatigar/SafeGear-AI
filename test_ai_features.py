#!/usr/bin/env python3
"""
Quick Test Script - Verify All 6 AI Features Are Working
Run this while the app is running to test all endpoints
"""

import requests
import json
import time
from datetime import datetime

# Configuration
BASE_URL = "http://localhost:5000"
ENDPOINTS = {
    "core_stats": "/api/stats",
    "workers": "/api/workers",
    "violations": "/api/violations",
    "status": "/api/status",
    "safety_report": "/api/safety-report",
    "anomalies": "/api/anomalies"
}

def print_header(text):
    """Print a formatted header."""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")

def test_endpoint(name, endpoint):
    """Test a single endpoint."""
    url = BASE_URL + endpoint
    try:
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ {name}")
            print(f"   URL: {url}")
            print(f"   Status: {response.status_code}")
            print(f"   Size: {len(json.dumps(data))} bytes")
            return True, data
        else:
            print(f"❌ {name} - HTTP {response.status_code}")
            return False, None
    except Exception as e:
        print(f"❌ {name} - Error: {str(e)}")
        return False, None

def show_workers_summary(data):
    """Show summary of worker data."""
    print("\n📊 WORKER SUMMARY:")
    if "workers" in data and data["workers"]:
        total = data.get("total_workers", len(data["workers"]))
        high_risk = data.get("high_risk_count", 0)
        print(f"   • Total workers: {total}")
        print(f"   • High risk (>60%): {high_risk}")
        
        for w in data["workers"][:3]:  # Show first 3
            print(f"\n   Worker {w.get('track_id', 'N/A')}:")
            print(f"      Compliance: {w.get('compliance_rate', 'N/A')}%")
            print(f"      Risk Score: {w.get('risk_score', 'N/A')}% {w.get('risk_label', '')}")
            print(f"      Violations: {w.get('total_violations', 0)}")
    else:
        print("   No workers detected yet. Run video for 30+ frames.")

def show_safety_report(data):
    """Show safety report excerpt."""
    print("\n📋 SAFETY REPORT EXCERPT:")
    if "report" in data:
        lines = data["report"].split('\n')[:15]
        for line in lines:
            if line.strip():
                print(f"   {line}")
    else:
        print("   No report generated yet.")

def show_anomalies(data):
    """Show anomaly alerts."""
    print("\n🚨 ANOMALIES DETECTED:")
    total = data.get("total_anomalies", 0)
    print(f"   Total: {total}")
    
    if data.get("anomalies"):
        for alert in data["anomalies"][:3]:
            print(f"\n   🔴 Worker {alert.get('worker_id')}:")
            print(f"      Time: {alert.get('time')}")
            print(f"      Reason: {alert.get('anomaly_reason', 'N/A')}")
    else:
        print("   No anomalies detected (normal behavior).")

def show_violations(data):
    """Show recent violations."""
    print("\n⚠️ RECENT VIOLATIONS:")
    alerts = data.get("violations", [])
    if alerts:
        print(f"   Total: {data.get('total', len(alerts))}")
        for alert in alerts[:5]:
            msg = alert.get("message", f"Worker {alert.get('worker_id')}: {alert.get('violation')}")
            print(f"   • {msg}")
    else:
        print("   No violations logged.")

def show_status(data):
    """Show pipeline status."""
    print("\n🎬 PIPELINE STATUS:")
    running = data.get("running", False)
    paused = data.get("paused", False)
    device = data.get("device", "unknown")
    gpu = data.get("using_gpu", False)
    custom = data.get("using_custom_model", False)
    
    status = "🔴 STOPPED"
    if running:
        status = "⏸️ PAUSED" if paused else "🟢 RUNNING"
    
    print(f"   Status: {status}")
    print(f"   Device: {device.upper()}")
    print(f"   GPU: {'Yes ✅' if gpu else 'No (CPU)'}")
    print(f"   Custom Model: {'Yes ✅' if custom else 'No (Using default)'}")

def show_core_stats(data):
    """Show core statistics."""
    print("\n📈 CORE STATISTICS:")
    print(f"   Active workers: {data.get('active_workers', 0)}")
    print(f"   Active violations: {data.get('active_violations', 0)}")
    print(f"   Frames processed: {data.get('frame_count', 0)}")
    print(f"   FPS: {data.get('fps', 0):.1f}")
    print(f"   AI profiles: {len(data.get('ai_worker_profiles', []))}")

def main():
    """Run all tests."""
    print_header("🤖 AI FEATURES TEST SUITE")
    print(f"Testing: {BASE_URL}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Test connectivity
    print("\n⏳ Testing endpoints...")
    results = {}
    
    for name, endpoint in ENDPOINTS.items():
        success, data = test_endpoint(name.replace('_', ' ').title(), endpoint)
        results[name] = (success, data)
        time.sleep(0.2)  # Brief pause between requests
    
    # Show summary
    print_header("FEATURE STATUS")
    
    passed = sum(1 for s, _ in results.values() if s)
    print(f"✅ Passed: {passed}/{len(ENDPOINTS)}")
    
    # Detailed analysis
    print_header("DETAILED ANALYSIS")
    
    # Feature 1,2,4: Workers with profiles and risk
    if results["workers"][0]:
        show_workers_summary(results["workers"][1])
    
    # Feature 3: Violations and alerts  
    if results["violations"][0]:
        show_violations(results["violations"][1])
    
    # Feature 5: Safety Report
    if results["safety_report"][0]:
        show_safety_report(results["safety_report"][1])
    
    # Feature 6: Anomalies
    if results["anomalies"][0]:
        show_anomalies(results["anomalies"][1])
    
    # Status and core stats
    if results["status"][0]:
        show_status(results["status"][1])
    
    if results["core_stats"][0]:
        show_core_stats(results["core_stats"][1])
    
    # Final summary
    print_header("FEATURE CHECKLIST")
    
    features = {
        "1. Worker Profiles": results["workers"][0],
        "2. Risk Scoring": results["workers"][0] and "risk_score" in str(results["workers"][1]),
        "3. Smart Alerts": results["violations"][0],
        "4. Worker API": results["workers"][0],
        "5. Safety Reports": results["safety_report"][0],
        "6. Anomaly Detection": results["anomalies"][0]
    }
    
    for feature, working in features.items():
        status = "✅" if working else "⏳"
        print(f"{status} {feature}")
    
    print("\n" + "="*70)
    if all(features.values()):
        print("🎉 ALL FEATURES WORKING! Ready for judges.")
    else:
        print("⏳ Some features not yet detected (wait for video processing).")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
