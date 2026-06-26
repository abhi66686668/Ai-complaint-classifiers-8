# Smart Complaint Classification System

An end-to-end AI-powered web application that classifies college complaints into departments using Machine Learning (Naive Bayes + TF-IDF), routes tickets automatically, and provides an admin dashboard with analytics.

---

## Features

- Text-based complaint classification into 5 departments
- Confidence scoring with human-review flagging (< 75% confidence)
- SQLite ticket tracking with status workflow: open → review → resolved
- Admin dashboard with stats, filtering, and inline resolve actions
- Feedback-based retraining using resolved tickets
- Email notification hooks (SMTP/Gmail)

---

## Setup Instructions

### 1. Prerequisites

- Python 3.8 or higher
- pip

### 2. Install dependencies

```bash
cd complaint_classifier
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

This reads `data/complaints.csv`, trains a TF-IDF + Naive Bayes pipeline, and saves the model artifacts to `model/`.

### 4. Run the application

```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/`      | User submission page |
| GET    | `/admin` | Admin dashboard |
| POST   | `/api/classify` | Classify a complaint, save ticket |
| GET    | `/api/tickets`  | List all tickets (supports `?status=open\|review\|resolved`) |
| PATCH  | `/api/tickets/<id>/resolve` | Resolve a ticket, optionally correct category |
| GET    | `/api/stats`   | Aggregated statistics |

### POST /api/classify

**Request body:**
```json
{ "complaint": "The WiFi keeps disconnecting in my room." }
```

**Response:**
```json
{
  "ticket_id":   "XK7P3QAB",
  "category":    "Network",
  "confidence":  0.934,
  "all_probs":   { "Network": 0.934, "Academic": 0.03, ... },
  "needs_review": false,
  "status":      "open"
}
```

### PATCH /api/tickets/<id>/resolve

**Request body (optional — omit `category` to keep original):**
```json
{ "category": "Maintenance" }
```

---

## How to Add New Departments

1. Add training samples to `data/complaints.csv` with the new category name.
2. Update `DEPARTMENT_EMAILS` in `notify.py` with the new department's email.
3. Update the badge color map in `static/style.css` (add `.badge-<lowercased-dept>`).
4. Retrain: `python train.py`

---

## How to Trigger Retraining

After accumulating resolved tickets, run:

```bash
python retrain.py
```

This merges the original CSV data with all resolved tickets (human-verified labels) and retrains the model from scratch. Restart `app.py` afterward for changes to take effect (the model is cached in memory per process).

---

## Email Notifications (Optional)

Set environment variables before starting the app:

```bash
set SMTP_USER=your_gmail@gmail.com
set SMTP_PASS=your_app_password
python app.py
```

If credentials are not set, the app logs notification attempts to the console instead of crashing.

---

## Project Structure

```
complaint_classifier/
├── data/
│   └── complaints.csv        # Training dataset
├── model/                    # Saved model artifacts (auto-created)
│   ├── classifier.pkl
│   └── vectorizer.pkl
├── templates/
│   ├── index.html            # User complaint form
│   └── admin.html            # Admin dashboard
├── static/
│   └── style.css             # Shared stylesheet
├── app.py                    # Flask application
├── train.py                  # Initial training script
├── predict.py                # Inference module
├── retrain.py                # Feedback-based retraining
├── notify.py                 # Email notification module
├── requirements.txt
└── README.md
```
