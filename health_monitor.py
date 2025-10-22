"""
Health Monitoring System for Chatbot ML Security
Provides health checks and system status monitoring.
"""

import psutil
import time
import logging
from datetime import datetime
from typing import Dict, Any
from collections import deque

logger = logging.getLogger(__name__)


class HealthMonitor:
    """Monitor system health and performance metrics."""

    def __init__(self):
        self.start_time = time.time()
        self.request_count = 0
        self.error_count = 0
        self.response_times = deque(maxlen=100)
        self.last_check = time.time()

    def record_request(self, response_time: float, success: bool = True):
        """Record a request and its performance."""
        self.request_count += 1
        if not success:
            self.error_count += 1
        self.response_times.append(response_time)

    def get_system_metrics(self) -> Dict[str, Any]:
        """Get current system metrics."""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')

            return {
                "cpu_usage_percent": cpu_percent,
                "memory_usage_percent": memory.percent,
                "memory_available_mb": memory.available / (1024 * 1024),
                "memory_total_mb": memory.total / (1024 * 1024),
                "disk_usage_percent": disk.percent,
                "disk_free_gb": disk.free / (1024 * 1024 * 1024),
            }
        except Exception as e:
            logger.error(f"Error getting system metrics: {e}")
            return {}

    def get_application_metrics(self) -> Dict[str, Any]:
        """Get application-specific metrics."""
        uptime = time.time() - self.start_time
        error_rate = (self.error_count / self.request_count * 100) if self.request_count > 0 else 0

        avg_response_time = sum(self.response_times) / len(self.response_times) if self.response_times else 0
        max_response_time = max(self.response_times) if self.response_times else 0
        min_response_time = min(self.response_times) if self.response_times else 0

        return {
            "uptime_seconds": uptime,
            "uptime_formatted": self._format_uptime(uptime),
            "total_requests": self.request_count,
            "total_errors": self.error_count,
            "error_rate_percent": error_rate,
            "avg_response_time_sec": avg_response_time,
            "max_response_time_sec": max_response_time,
            "min_response_time_sec": min_response_time,
            "requests_per_minute": self._calculate_rpm(),
        }

    def _format_uptime(self, seconds: float) -> str:
        """Format uptime in human-readable format."""
        hours, remainder = divmod(int(seconds), 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours}h {minutes}m {seconds}s"

    def _calculate_rpm(self) -> float:
        """Calculate requests per minute."""
        uptime = time.time() - self.start_time
        if uptime < 60:
            return self.request_count / (uptime / 60) if uptime > 0 else 0
        return self.request_count / (uptime / 60)

    def get_health_status(self) -> Dict[str, Any]:
        """
        Get overall health status.

        Returns:
            Dictionary with health status and metrics
        """
        system_metrics = self.get_system_metrics()
        app_metrics = self.get_application_metrics()

        # Determine health status
        is_healthy = True
        issues = []

        # Check CPU
        if system_metrics.get("cpu_usage_percent", 0) > 90:
            is_healthy = False
            issues.append("High CPU usage")

        # Check memory
        if system_metrics.get("memory_usage_percent", 0) > 90:
            is_healthy = False
            issues.append("High memory usage")

        # Check disk
        if system_metrics.get("disk_usage_percent", 0) > 95:
            is_healthy = False
            issues.append("Low disk space")

        # Check error rate
        if app_metrics.get("error_rate_percent", 0) > 10:
            is_healthy = False
            issues.append("High error rate")

        # Check response time
        if app_metrics.get("avg_response_time_sec", 0) > 10:
            is_healthy = False
            issues.append("Slow response times")

        status = "healthy" if is_healthy else "degraded"

        return {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "healthy": is_healthy,
            "issues": issues,
            "system": system_metrics,
            "application": app_metrics,
        }

    def log_health_status(self):
        """Log current health status."""
        status = self.get_health_status()

        if status["healthy"]:
            logger.info(f"Health check: {status['status'].upper()} - {status['application']['total_requests']} requests, "
                       f"{status['application']['error_rate_percent']:.1f}% errors")
        else:
            logger.warning(f"Health check: {status['status'].upper()} - Issues: {', '.join(status['issues'])}")

        # Log detailed metrics in debug mode
        logger.debug(f"CPU: {status['system'].get('cpu_usage_percent', 0):.1f}%, "
                    f"Memory: {status['system'].get('memory_usage_percent', 0):.1f}%, "
                    f"Disk: {status['system'].get('disk_usage_percent', 0):.1f}%")


# Global health monitor instance
health_monitor = HealthMonitor()


def get_health() -> Dict[str, Any]:
    """Get current health status."""
    return health_monitor.get_health_status()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test health monitoring
    monitor = HealthMonitor()

    # Simulate some requests
    for i in range(10):
        monitor.record_request(response_time=0.5 + (i * 0.1), success=(i % 5 != 0))
        time.sleep(0.1)

    # Get and print health status
    health = monitor.get_health_status()
    print("\n=== Health Status ===")
    print(f"Status: {health['status'].upper()}")
    print(f"Healthy: {health['healthy']}")
    if health['issues']:
        print(f"Issues: {', '.join(health['issues'])}")
    print(f"\nUptime: {health['application']['uptime_formatted']}")
    print(f"Total Requests: {health['application']['total_requests']}")
    print(f"Error Rate: {health['application']['error_rate_percent']:.2f}%")
    print(f"Avg Response Time: {health['application']['avg_response_time_sec']:.3f}s")
