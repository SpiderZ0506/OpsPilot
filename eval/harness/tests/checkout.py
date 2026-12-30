"""Build a small test fixture without reading or modifying local recordings."""

from __future__ import annotations

import atexit
import tempfile
from functools import cache
from pathlib import Path

from eval.harness.synthesize import ReplayWindowBuilder

CHECKOUT_INCIDENT = "checkout-contract-regression-20261207"


@cache
def checkout_dir() -> Path:
    tmp = tempfile.TemporaryDirectory(prefix="opspilot-test-")
    atexit.register(tmp.cleanup)
    root = Path(tmp.name)
    window = ReplayWindowBuilder(
        CHECKOUT_INCIDENT,
        window_start="2026-01-01T10:00:00+08:00",
        window_end="2026-01-01T11:00:00+08:00",
        topology={
            "gateway-service": {"downstream": ["order-service"]},
            "order-service": {
                "upstream": ["gateway-service"],
                "downstream": ["payment-service", "inventory-service"],
            },
            "payment-service": {"upstream": ["order-service"]},
            "inventory-service": {"upstream": ["order-service"]},
        },
    )
    window.add_alert("order-service", "CheckoutPaymentFailure", "critical", "Check payment-service")
    window.add_alert(
        "payment-service", "PaymentAuthorizationRejected", "critical",
        "Authorization failed", ends_at=window.at(45), status="resolved",
    )
    window.add_metric_series("order-service", "error_rate", [0, 8, 0])
    window.add_metric_series("payment-service", "error_rate", [0, 42, 0.3])
    window.add_metric_series("payment-service", "rt", [115, 400, 120])
    window.add_metric_series("inventory-service", "error_rate", [0.2, 0.1])
    window.add_log("order-service", "Could not reach payment-service")
    window.add_log("payment-service", "JWT audience mismatch", count=3)
    window.add_change("order-service", "CHG-ORD-8841", "config", "Update client")
    window.add_change("payment-service", "CHG-PAY-3920", "deployment", "New version")
    window.add_change(
        "payment-service", "CHG-PAY-3921", "rollback", "Restore version",
        started_at=window.at(40),
    )
    window.write(root)
    return root
