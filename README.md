# PlaceIQ — AI-Powered Career Guidance & Placement System

An advanced Flask + scikit-learn web application for student placement prediction and career guidance.

## Features

### Core
- **ML Placement Prediction** — Gradient Boosting model predicts top company matches with confidence scores
- **Placement Readiness Score** — Composite 0–100 score based on CGPA, coding, communication, internships, projects, certifications
- **Profile Weakness Analysis** — Explains *why* a student may not get placed with severity ratings

### New Career Tools
- **Skill Gap Analysis** — Compare student skills vs industry requirements for 8 career roles with visual match dashboard
- **Career Role Prediction** — Predicts eligible roles: Software Developer, Data Scientist, Cloud Engineer, etc.
- **Career Roadmap Generator** — Month-by-month personalized action plan to reach target role
- **Interview Preparation** — HR questions, Aptitude Q&A with solutions, Technical MCQs by technology
- **Resume ATS Scoring** — Enhanced resume checker: ATS keyword density, action words, section completeness, word count, grade

### Analytics & Explorer
- **Company Explorer** — Browse all companies, get eligibility check, required skills, prep tips
- **Analytics Dashboard** — Charts: company distribution, CGPA buckets, package by company, coding scores

## Setup

```bash
pip install -r requirements.txt
python train_model.py   # Train ML model (first run)
python app.py           # Start server → http://localhost:5000
```

## Tech Stack
- **Backend**: Flask, scikit-learn (Gradient Boosting), pandas, numpy
- **Frontend**: Jinja2, Chart.js, Font Awesome, Inter font
- **ML**: GradientBoostingClassifier, StandardScaler, LabelEncoder
