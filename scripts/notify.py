#!/usr/bin/env python3
"""Send email notification via SMTP. Config via .notify.conf or env vars.

Usage:
    python scripts/notify.py "Subject line" "Body text"

Configuration (checked in order):
    1. .notify.conf (INI file in repo root, gitignored)
    2. Environment variables: NOTIFY_TO, NOTIFY_FROM, NOTIFY_SMTP_HOST,
       NOTIFY_SMTP_PORT, NOTIFY_SMTP_PASS

If no config found, prints a warning and exits 0 (never breaks the autoloop).
"""

import configparser
import os
import smtplib
import sys
from email.mime.text import MIMEText
from pathlib import Path


def load_config():
    """Load notification config from .notify.conf or env vars."""
    conf_path = Path(__file__).resolve().parent.parent / ".notify.conf"

    if conf_path.exists():
        config = configparser.ConfigParser()
        config.read(conf_path)
        if "notify" in config:
            section = config["notify"]
            return {
                "to": section.get("to", ""),
                "from": section.get("from", ""),
                "smtp_host": section.get("smtp_host", "smtp.gmail.com"),
                "smtp_port": int(section.get("smtp_port", "587")),
                "smtp_pass": section.get("smtp_pass", ""),
            }

    # Fall back to env vars
    to = os.environ.get("NOTIFY_TO", "")
    from_ = os.environ.get("NOTIFY_FROM", "")
    smtp_pass = os.environ.get("NOTIFY_SMTP_PASS", "")
    if to and from_ and smtp_pass:
        return {
            "to": to,
            "from": from_,
            "smtp_host": os.environ.get("NOTIFY_SMTP_HOST", "smtp.gmail.com"),
            "smtp_port": int(os.environ.get("NOTIFY_SMTP_PORT", "587")),
            "smtp_pass": smtp_pass,
        }

    return None


def send_email(subject, body, config):
    """Send an email via SMTP with TLS. Supports comma-separated recipients."""
    recipients = [addr.strip() for addr in config["to"].split(",")]
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = config["from"]
    msg["To"] = ", ".join(recipients)

    with smtplib.SMTP(config["smtp_host"], config["smtp_port"], timeout=10) as server:
        server.starttls()
        server.login(config["from"], config["smtp_pass"])
        server.send_message(msg)


def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/notify.py \"Subject\" \"Body\"")
        sys.exit(1)

    subject = sys.argv[1]
    body = sys.argv[2]

    config = load_config()
    if config is None:
        print("[notify] No config found (.notify.conf or env vars). Skipping email.")
        sys.exit(0)

    if not config["to"] or not config["from"] or not config["smtp_pass"]:
        print("[notify] Incomplete config (missing to/from/smtp_pass). Skipping email.")
        sys.exit(0)

    try:
        send_email(subject, body, config)
        print(f"[notify] Email sent to {config['to']}: {subject}")
    except Exception as e:
        print(f"[notify] Failed to send email: {e}")
        # Exit 0 — never break the autoloop over a notification failure
        sys.exit(0)


if __name__ == "__main__":
    main()
