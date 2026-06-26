"""
app.py — Flask web application for the Smart Complaint Classification System.
"""

import os
import random
import string
import sqlite3
from datetime import datetime, timezone

from flask import Flask, request, jsonify, render_template, g

from predict import predict_complaint
from notify import send_notification

app = Flask(__name__)

DB_PATH = "complaints.db"


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    """Return a per-request SQLite connection stored on Flask's g object."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row  # rows behave like dicts
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create the tickets table if it doesn't exist yet."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id           TEXT PRIMARY KEY,
                complaint    TEXT NOT NULL,
                category     TEXT NOT NULL,
                confidence   REAL NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                status       TEXT NOT NULL DEFAULT 'open',
                submitted_at TEXT NOT NULL,
                resolved_at  TEXT
            )
            """
        )
        conn.commit()


def generate_ticket_id() -> str:
    """Return a random 8-character uppercase alphanumeric ticket ID."""
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


def row_to_dict(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in row.keys()}


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/admin")
def admin():
    return render_template("admin.html")


# ---------------------------------------------------------------------------
# API — classify
# ---------------------------------------------------------------------------

@app.route("/api/classify", methods=["POST"])
def classify():
    data = request.get_json(silent=True)
    if not data or not data.get("complaint", "").strip():
        return jsonify({"error": "complaint text is required"}), 400

    complaint_text = data["complaint"].strip()
    if len(complaint_text) < 10:
        return jsonify({"error": "complaint is too short"}), 400

    try:
        result = predict_complaint(complaint_text)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    # Persist ticket
    ticket_id = generate_ticket_id()
    submitted_at = datetime.now(timezone.utc).isoformat()
    status = "review" if result["needs_review"] else "open"

    db = get_db()
    db.execute(
        """
        INSERT INTO tickets (id, complaint, category, confidence, needs_review, status, submitted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticket_id,
            complaint_text,
            result["category"],
            result["confidence"],
            int(result["needs_review"]),
            status,
            submitted_at,
        ),
    )
    db.commit()

    # Fire-and-forget notification (non-blocking; errors are logged, not raised)
    send_notification(ticket_id, result["category"], complaint_text)

    return jsonify(
        {
            "ticket_id": ticket_id,
            "category": result["category"],
            "confidence": result["confidence"],
            "all_probs": result["all_probs"],
            "needs_review": result["needs_review"],
            "status": status,
        }
    )


# ---------------------------------------------------------------------------
# API — tickets
# ---------------------------------------------------------------------------

@app.route("/api/tickets", methods=["GET"])
def get_tickets():
    status_filter = request.args.get("status")
    db = get_db()

    if status_filter:
        rows = db.execute(
            "SELECT * FROM tickets WHERE status = ? ORDER BY submitted_at DESC",
            (status_filter,),
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM tickets ORDER BY submitted_at DESC"
        ).fetchall()

    return jsonify([row_to_dict(r) for r in rows])


@app.route("/api/tickets/<ticket_id>/resolve", methods=["PATCH"])
def resolve_ticket(ticket_id: str):
    data = request.get_json(silent=True) or {}
    corrected_category = data.get("category")

    db = get_db()
    ticket = db.execute(
        "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
    ).fetchone()

    if not ticket:
        return jsonify({"error": "ticket not found"}), 404

    resolved_at = datetime.now(timezone.utc).isoformat()
    new_category = corrected_category if corrected_category else ticket["category"]

    db.execute(
        """
        UPDATE tickets
        SET status = 'resolved', resolved_at = ?, category = ?
        WHERE id = ?
        """,
        (resolved_at, new_category, ticket_id),
    )
    db.commit()

    updated = db.execute(
        "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
    ).fetchone()
    return jsonify(row_to_dict(updated))


# ---------------------------------------------------------------------------
# API — stats
# ---------------------------------------------------------------------------

@app.route("/api/stats", methods=["GET"])
def get_stats():
    db = get_db()

    by_category = db.execute(
        """
        SELECT category,
               COUNT(*)           AS count,
               ROUND(AVG(confidence), 3) AS avg_confidence
        FROM tickets
        GROUP BY category
        ORDER BY count DESC
        """
    ).fetchall()

    by_status = db.execute(
        """
        SELECT status, COUNT(*) AS count
        FROM tickets
        GROUP BY status
        """
    ).fetchall()

    pending_review = db.execute(
        "SELECT COUNT(*) FROM tickets WHERE needs_review = 1 AND status = 'review'"
    ).fetchone()[0]

    total_tickets = db.execute(
        "SELECT COUNT(*) FROM tickets"
    ).fetchone()[0]

    avg_conf_row = db.execute(
        "SELECT ROUND(AVG(confidence), 3) FROM tickets"
    ).fetchone()[0]
    avg_confidence_overall = avg_conf_row if avg_conf_row is not None else 0.0

    return jsonify(
        {
            "by_category": [row_to_dict(r) for r in by_category],
            "by_status": [row_to_dict(r) for r in by_status],
            "pending_review": pending_review,
            "total_tickets": total_tickets,
            "avg_confidence_overall": avg_confidence_overall,
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
