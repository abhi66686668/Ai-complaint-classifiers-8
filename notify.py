"""
notify.py — Send email notifications to department inboxes.
Credentials are read from environment variables SMTP_USER and SMTP_PASS.
Falls back to console logging when credentials are absent.
"""

import os
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Department → responsible email mapping
DEPARTMENT_EMAILS = {
    "Network": "network@college.edu",
    "Electricity": "electricity@college.edu",
    "Academic": "academic@college.edu",
    "Canteen": "canteen@college.edu",
    "Maintenance": "maintenance@college.edu",
}

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587


def send_notification(ticket_id: str, category: str, complaint: str) -> bool:
    """
    Send an email notification to the department responsible for the ticket.

    Returns True if sent successfully, False otherwise.
    """
    smtp_user = os.environ.get("SMTP_USER")
    smtp_pass = os.environ.get("SMTP_PASS")

    recipient = DEPARTMENT_EMAILS.get(category, "admin@college.edu")

    # Compose message body
    body = (
        f"A new complaint has been filed and routed to your department.\n\n"
        f"Ticket ID : {ticket_id}\n"
        f"Department: {category}\n"
        f"Complaint : {complaint}\n\n"
        f"Please log in to the admin dashboard to review and resolve this ticket."
    )

    # If SMTP credentials are missing, log instead of crashing
    if not smtp_user or not smtp_pass:
        logger.info(
            "[NOTIFY] No SMTP credentials set. Would send to %s — Ticket %s: %s",
            recipient,
            ticket_id,
            complaint[:80],
        )
        return False

    try:
        msg = MIMEMultipart()
        msg["From"] = smtp_user
        msg["To"] = recipient
        msg["Subject"] = f"[Complaint Portal] New Ticket {ticket_id} — {category}"
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
            server.ehlo()
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipient, msg.as_string())

        logger.info("[NOTIFY] Email sent to %s for ticket %s", recipient, ticket_id)
        return True

    except Exception as exc:
        logger.error("[NOTIFY] Failed to send email: %s", exc)
        return False
