"""
PlaceIQ — AI-Powered Career Guidance & Placement System
Flask + scikit-learn web application (Upgraded Version)
"""

import os, json, uuid, random
from flask import (Flask, render_template, request,
                   redirect, url_for, session, jsonify, flash)
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
import joblib
from PyPDF2 import PdfReader
from docx import Document

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "placeiq_secret_2024"

UPLOAD_FOLDER  = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXT    = {"pdf", "doc", "docx"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ── Load ML artefacts ──────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
model   = joblib.load(os.path.join(MODEL_DIR, "placement_model.pkl"))
le      = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
scaler  = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

with open(os.path.join(MODEL_DIR, "feature_importance.json")) as f:
    feature_importance = json.load(f)
with open(os.path.join(MODEL_DIR, "company_stats.json")) as f:
    company_stats_raw = json.load(f)

# ── Load company eligibility data ──────────────────────────────────────────────
COMPANY_PATH = os.path.join(os.path.dirname(__file__), "data", "Company_skills.csv")
company_df   = pd.read_csv(COMPANY_PATH)

FEATURES = ["CGPA", "Coding_Score", "Communication_Score",
            "Internships", "Projects", "Certifications"]

# ── Industry skills map ────────────────────────────────────────────────────────
INDUSTRY_SKILLS = {
    "Software Developer": ["DSA", "Java", "Python", "OOP", "System Design", "Git", "SQL"],
    "Data Analyst":       ["Python", "SQL", "Excel", "Power BI", "Tableau", "Statistics"],
    "Data Scientist":     ["Python", "Machine Learning", "Deep Learning", "NLP", "Statistics", "TensorFlow"],
    "Cloud Engineer":     ["AWS", "Azure", "GCP", "Linux", "Docker", "Kubernetes", "Terraform"],
    "Cybersecurity Analyst": ["Networking", "Linux", "Ethical Hacking", "SIEM", "Python", "Risk Analysis"],
    "Business Analyst":   ["SQL", "Excel", "Power BI", "Communication", "Agile", "Requirements Analysis"],
    "Web Developer":      ["HTML", "CSS", "JavaScript", "React", "Node.js", "REST APIs", "Git"],
    "DevOps Engineer":    ["Docker", "Kubernetes", "CI/CD", "Linux", "Git", "AWS", "Ansible"],
}

ROLE_THRESHOLDS = {
    "Software Developer":    {"min_cgpa": 6.5, "min_coding": 60},
    "Data Analyst":          {"min_cgpa": 6.0, "min_coding": 50},
    "Data Scientist":        {"min_cgpa": 7.0, "min_coding": 70},
    "Cloud Engineer":        {"min_cgpa": 6.5, "min_coding": 55},
    "Cybersecurity Analyst": {"min_cgpa": 6.0, "min_coding": 50},
    "Business Analyst":      {"min_cgpa": 6.0, "min_coding": 40},
    "Web Developer":         {"min_cgpa": 6.0, "min_coding": 55},
    "DevOps Engineer":       {"min_cgpa": 6.5, "min_coding": 60},
}

INTERVIEW_QUESTIONS = {
    "hr": [
        "Tell me about yourself.",
        "Where do you see yourself in 5 years?",
        "What are your greatest strengths and weaknesses?",
        "Why do you want to work at this company?",
        "Describe a challenge you faced and how you overcame it.",
        "How do you handle pressure and tight deadlines?",
        "Are you a team player or do you prefer working alone?",
        "What motivates you to perform well at work?",
        "How do you prioritize your tasks when you have multiple deadlines?",
        "Do you have any questions for us?",
    ],
    "aptitude": [
        {"q": "If a train travels 60 km in 45 minutes, what is its speed in km/hr?", "a": "80 km/hr", "exp": "Speed = Distance/Time = 60/(45/60) = 80 km/hr"},
        {"q": "Find the next number: 2, 6, 12, 20, 30, ?", "a": "42", "exp": "Differences: 4,6,8,10,12 → next is 30+12=42"},
        {"q": "A bag has 4 red and 6 blue balls. Probability of picking a red ball?", "a": "2/5", "exp": "4/(4+6) = 4/10 = 2/5"},
        {"q": "If 5 workers complete a job in 12 days, how many days for 3 workers?", "a": "20 days", "exp": "5×12 = 3×x → x = 60/3 = 20 days"},
        {"q": "What is 15% of 240?", "a": "36", "exp": "240 × 15/100 = 36"},
        {"q": "A car depreciates 20% every year. Value after 2 years if initial is ₹5,00,000?", "a": "₹3,20,000", "exp": "500000 × 0.8 × 0.8 = 320000"},
    ],
    "technical": {
        "Python":   ["What is the difference between a list and a tuple?", "Explain list comprehensions with an example.", "What is a decorator in Python?", "Explain the difference between deep copy and shallow copy."],
        "Java":     ["What is the difference between == and .equals()?", "Explain polymorphism with an example.", "What is the difference between abstract class and interface?", "What is garbage collection in Java?"],
        "SQL":      ["What is the difference between INNER JOIN and LEFT JOIN?", "Explain the difference between WHERE and HAVING.", "What are indexes and why are they used?", "Write a query to find the second highest salary."],
        "DSA":      ["What is the time complexity of binary search?", "Explain the difference between stack and queue.", "What is a hash table and how does it handle collisions?", "Explain BFS and DFS with use cases."],
        "General":  ["What is OOP and its four pillars?", "Explain the MVC architecture pattern.", "What is REST API?", "Difference between GET and POST requests?", "What is DBMS and RDBMS?"],
    }
}

# ── Helpers ────────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def extract_resume_text(filepath):
    text = ""
    if filepath.endswith(".pdf"):
        try:
            reader = PdfReader(filepath)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except: pass
    elif filepath.endswith(".docx"):
        try:
            doc = Document(filepath)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except: pass
    return text.lower()

def analyze_resume(text):
    """Enhanced ATS Resume Analysis"""
    score = 100
    drawbacks = []
    suggestions = []

    # Section checks
    sections = {
        "education": "Education Section",
        "project": "Projects Section",
        "internship": "Internship Section",
        "skill": "Skills Section",
        "certification": "Certifications Section",
        "achievement": "Achievements Section",
        "objective": "Career Objective / Summary",
    }
    for keyword, section_name in sections.items():
        if keyword not in text:
            drawbacks.append(f"Missing {section_name}")
            suggestions.append(f"Add a clear {section_name}.")
            score -= 8

    # Profile links
    if "github" not in text:
        drawbacks.append("GitHub profile not found")
        suggestions.append("Add your GitHub profile link.")
        score -= 5
    if "linkedin" not in text:
        drawbacks.append("LinkedIn profile not found")
        suggestions.append("Add your LinkedIn profile URL.")
        score -= 5

    # Length check
    words = len(text.split())
    if words < 250:
        drawbacks.append("Resume content is too short (under 250 words)")
        suggestions.append("Expand project descriptions and add achievement metrics.")
        score -= 10
    elif words > 1200:
        drawbacks.append("Resume may be too long (over 1200 words for fresher)")
        suggestions.append("Keep resume to 1 page for freshers. Focus on top projects.")
        score -= 5

    # Action words
    action_words = ["developed", "built", "created", "implemented", "designed", "led",
                    "architected", "deployed", "optimized", "automated", "managed", "achieved"]
    found_actions = [w for w in action_words if w in text]
    if len(found_actions) < 3:
        drawbacks.append("Too few action-oriented descriptions")
        suggestions.append("Use strong action verbs: Developed, Built, Implemented, Optimized.")
        score -= 8

    # ATS keywords
    ats_keywords = ["python", "java", "sql", "git", "api", "database", "algorithm", "software"]
    found_kw = [k for k in ats_keywords if k in text]
    ats_hit_rate = len(found_kw) / len(ats_keywords) * 100
    if ats_hit_rate < 40:
        drawbacks.append("Low ATS keyword density — resume may not pass automated screening")
        suggestions.append("Include technical keywords relevant to your target role (Python, SQL, APIs, etc.).")
        score -= 10

    # Quantification check
    has_numbers = any(char.isdigit() for char in text)
    if not has_numbers:
        drawbacks.append("No quantified achievements found")
        suggestions.append("Add numbers: 'Improved performance by 30%', 'Built app used by 500+ users'.")
        score -= 7

    score = max(score, 0)

    # Grade
    if score >= 85:
        grade = "Excellent"
    elif score >= 70:
        grade = "Good"
    elif score >= 50:
        grade = "Average"
    else:
        grade = "Needs Work"

    return {
        "score": score,
        "grade": grade,
        "ats_hit_rate": round(ats_hit_rate),
        "word_count": words,
        "drawbacks": drawbacks,
        "suggestions": suggestions,
        "found_actions": found_actions,
        "found_keywords": found_kw,
    }

def predict_placement(cgpa, coding, comm, internships, projects, certs):
    X = np.array([[cgpa, coding, comm, internships, projects, certs]])
    X_sc = scaler.transform(X)
    probs = model.predict_proba(X_sc)[0]
    top5_idx = np.argsort(probs)[::-1][:5]
    results = []
    for i in top5_idx:
        results.append({
            "company": le.classes_[i],
            "probability": round(float(probs[i]) * 100, 1)
        })
    return results

def get_eligible_companies(cgpa, coding, comm, internships, projects, certs):
    eligible = []
    for _, row in company_df.iterrows():
        try:
            min_cgpa = float(str(row["Minimum CGPA"]).replace("+", ""))
        except:
            min_cgpa = 6.0
        if cgpa >= min_cgpa:
            eligible.append({
                "company":    row["Company"],
                "category":   row["Company Category"],
                "role":       row["Fresher Role Name"],
                "track":      row["Hiring Track"],
                "min_cgpa":   row["Minimum CGPA"],
                "core_skills": row["Core Skills"],
                "preferred_skills": row["Preferred Skills"],
                "package":    row["Package Range"],
                "difficulty": row["Hiring Difficulty"],
                "rounds":     row["Interview Rounds"],
            })
    return eligible

def placement_score(cgpa, coding, comm, internships, projects, certs):
    score  = (cgpa / 10)         * 30
    score += (coding / 100)      * 25
    score += (comm / 100)        * 20
    score += min(internships, 3) / 3 * 10
    score += min(projects, 5)    / 5 * 10
    score += min(certs, 5)       / 5 * 5
    return round(score, 1)

def get_weaknesses(cgpa, coding, comm, internships, projects, certs):
    """Return list of profile weaknesses with severity."""
    issues = []
    if cgpa < 7.0:
        issues.append({"factor": "CGPA", "value": cgpa, "target": "7.0+", "severity": "high" if cgpa < 6.5 else "medium", "msg": f"CGPA {cgpa} is below the preferred 7.0+ threshold for most companies."})
    if coding < 60:
        issues.append({"factor": "Coding Score", "value": coding, "target": "70+", "severity": "high" if coding < 40 else "medium", "msg": f"Coding score {coding}/100 — focus on DSA practice on LeetCode/HackerRank."})
    if comm < 60:
        issues.append({"factor": "Communication", "value": comm, "target": "70+", "severity": "medium", "msg": f"Communication score {comm}/100 — practice group discussions and mock interviews."})
    if internships == 0:
        issues.append({"factor": "Internships", "value": 0, "target": "1+", "severity": "high", "msg": "No internship experience — actively apply for summer/winter internships."})
    if projects < 2:
        issues.append({"factor": "Projects", "value": projects, "target": "3+", "severity": "medium", "msg": f"Only {projects} project(s) — build 2-3 portfolio projects with GitHub links."})
    if certs < 2:
        issues.append({"factor": "Certifications", "value": certs, "target": "3+", "severity": "low", "msg": f"Only {certs} certification(s) — earn certifications from NPTEL, Coursera, or AWS."})
    return issues

def predict_roles(cgpa, coding, comm, internships, projects, certs, student_skills=""):
    """Predict suitable career roles."""
    student_skills_lower = student_skills.lower()
    roles = []
    for role, thresh in ROLE_THRESHOLDS.items():
        if cgpa >= thresh["min_cgpa"] and coding >= thresh["min_coding"]:
            skill_match = sum(1 for s in INDUSTRY_SKILLS[role] if s.lower() in student_skills_lower)
            match_pct = round((skill_match / len(INDUSTRY_SKILLS[role])) * 100)
            roles.append({"role": role, "eligible": True, "skill_match": match_pct,
                          "required_skills": INDUSTRY_SKILLS[role]})
        else:
            roles.append({"role": role, "eligible": False, "skill_match": 0,
                          "required_skills": INDUSTRY_SKILLS[role]})
    roles.sort(key=lambda x: (x["eligible"], x["skill_match"]), reverse=True)
    return roles

def get_skill_gap(student_skills, target_role):
    """Return skill gap for a specific role."""
    student_skills_lower = student_skills.lower()
    required = INDUSTRY_SKILLS.get(target_role, [])
    present = [s for s in required if s.lower() in student_skills_lower]
    missing = [s for s in required if s.lower() not in student_skills_lower]
    return {"present": present, "missing": missing, "match_pct": round(len(present)/len(required)*100) if required else 0}

def generate_roadmap(cgpa, coding, internships, projects, certs, target_role="Software Developer"):
    """Generate a 6-month career roadmap."""
    months = []
    month = 1

    if coding < 60:
        months.append({"month": month, "title": "DSA & Coding Foundation",
            "tasks": ["Complete DSA basics: Arrays, Strings, LinkedList on LeetCode",
                      "Solve 30 Easy problems on LeetCode / HackerRank",
                      "Pick a primary language: Python or Java"],
            "goal": "Reach 60+ coding score"})
        month += 1

    if projects < 2:
        months.append({"month": month, "title": "Build Portfolio Projects",
            "tasks": [f"Start a {target_role}-related project (e.g. Todo App / Student DB)",
                      "Push project to GitHub with a good README",
                      "Deploy it on Railway/Render/Vercel for portfolio"],
            "goal": "Have 2+ GitHub projects"})
        month += 1

    if internships == 0:
        months.append({"month": month, "title": "Internship Hunt",
            "tasks": ["Apply on Internshala, LinkedIn, AngelList",
                      "Prepare resume with projects and skills",
                      "Apply to 5-10 positions per week"],
            "goal": "Land 1 internship"})
        month += 1

    if certs < 2:
        months.append({"month": month, "title": "Earn Certifications",
            "tasks": ["Complete NPTEL or Coursera course in your target domain",
                      "Earn 1 certification (AWS Cloud Practitioner / Google IT Support)",
                      "Add certification to resume and LinkedIn"],
            "goal": "Have 2+ certifications"})
        month += 1

    months.append({"month": month, "title": "Interview Preparation",
        "tasks": ["Practice mock interviews on Pramp or InterviewBit",
                  "Prepare answers for top 20 HR questions",
                  "Practice aptitude: R.S. Aggarwal or IndiaBix"],
        "goal": "Be interview-ready"})
    month += 1

    months.append({"month": month, "title": "Apply & Network",
        "tasks": ["Update resume and LinkedIn profile",
                  "Apply to 20+ companies on Naukri, LinkedIn, company websites",
                  "Attend college placement drives and off-campus drives"],
        "goal": "Get placed!"})

    return months

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    profile = session.get("profile", {})
    results = session.get("results", [])
    score   = session.get("score", 0)
    return render_template("dashboard.html", profile=profile, results=results, score=score)

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if request.method == "POST":
        session["profile"] = {
            "name":         request.form.get("name", ""),
            "roll":         request.form.get("roll", ""),
            "branch":       request.form.get("branch", ""),
            "email":        request.form.get("email", ""),
            "phone":        request.form.get("phone", ""),
            "cgpa":         float(request.form.get("cgpa", 0)),
            "coding":       int(request.form.get("coding", 0)),
            "comm":         int(request.form.get("comm", 0)),
            "internships":  int(request.form.get("internships", 0)),
            "projects":     int(request.form.get("projects", 0)),
            "certs":        int(request.form.get("certs", 0)),
            "skills":       request.form.get("skills", ""),
            "linkedin":     request.form.get("linkedin", ""),
            "github":       request.form.get("github", ""),
            "resume":       session.get("profile", {}).get("resume", ""),
        }
        flash("Profile saved successfully!", "success")
        return redirect(url_for("predict"))
    return render_template("profile.html", profile=session.get("profile", {}))

@app.route("/predict", methods=["GET", "POST"])
def predict():
    profile = session.get("profile", {})
    if request.method == "POST":
        cgpa        = float(request.form.get("cgpa", 0))
        coding      = int(request.form.get("coding", 0))
        comm        = int(request.form.get("comm", 0))
        internships = int(request.form.get("internships", 0))
        projects    = int(request.form.get("projects", 0))
        certs       = int(request.form.get("certs", 0))

        results   = predict_placement(cgpa, coding, comm, internships, projects, certs)
        eligible  = get_eligible_companies(cgpa, coding, comm, internships, projects, certs)
        score     = placement_score(cgpa, coding, comm, internships, projects, certs)
        weaknesses = get_weaknesses(cgpa, coding, comm, internships, projects, certs)

        session["results"]    = results
        session["eligible"]   = eligible
        session["score"]      = score
        session["weaknesses"] = weaknesses
        session["inputs"]     = {
            "cgpa": cgpa, "coding": coding, "comm": comm,
            "internships": internships, "projects": projects, "certs": certs
        }
        return render_template("results.html",
                               results=results, eligible=eligible, score=score,
                               weaknesses=weaknesses, inputs=session["inputs"], profile=profile)
    return render_template("predict.html", profile=profile)

@app.route("/analysis")
def analysis():
    data_path = os.path.join(os.path.dirname(__file__), "data", "placement_data_enhanced.csv")
    df = pd.read_csv(data_path)
    df["COMPANY"] = df["COMPANY"].str.strip().str.title()
    company_dist = df["COMPANY"].value_counts().head(10).to_dict()
    avg_cgpa     = round(df["CGPA"].mean(), 2)
    avg_coding   = round(df["Coding_Score"].mean(), 2)
    avg_package  = round(df["PACKAGE(CTC)"].mean(), 2)
    bins   = [6, 7, 7.5, 8, 8.5, 9, 10]
    labels = ["6-7", "7-7.5", "7.5-8", "8-8.5", "8.5-9", "9+"]
    df["CGPA_Range"] = pd.cut(df["CGPA"], bins=bins, labels=labels)
    cgpa_dist = df["CGPA_Range"].value_counts().sort_index().to_dict()
    pkg_by_company = (df.groupby("COMPANY")["PACKAGE(CTC)"].mean()
                        .sort_values(ascending=False).head(10).round(2).to_dict())
    coding_dist = df["Coding_Score"].value_counts().sort_index().to_dict()
    return render_template("analysis.html",
                           company_dist=json.dumps(company_dist),
                           cgpa_dist=json.dumps({str(k): v for k, v in cgpa_dist.items()}),
                           pkg_by_company=json.dumps(pkg_by_company),
                           coding_dist=json.dumps({str(k): v for k, v in coding_dist.items()}),
                           feature_importance=json.dumps(feature_importance),
                           avg_cgpa=avg_cgpa, avg_coding=avg_coding,
                           avg_package=avg_package, total_students=len(df))

@app.route("/resume", methods=["GET", "POST"])
def resume():
    profile = session.get("profile", {})
    if request.method == "POST":
        if "resume" not in request.files:
            flash("No file selected.", "error")
            return redirect(request.url)
        file = request.files["resume"]
        if file.filename == "":
            flash("No file selected.", "error")
            return redirect(request.url)
        if file and allowed_file(file.filename):
            ext      = file.filename.rsplit(".", 1)[1].lower()
            filename = secure_filename(f"{uuid.uuid4().hex}.{ext}")
            file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))
            p = session.get("profile", {})
            p["resume"] = filename
            p["resume_original"] = file.filename
            session["profile"] = p
            flash("Resume uploaded successfully!", "success")
            return redirect(url_for("resume"))
        else:
            flash("Invalid file type. Please upload PDF, DOC, or DOCX.", "error")
    return render_template("resume.html", profile=profile)

@app.route("/resume-analysis")
def resume_analysis():
    profile = session.get("profile", {})
    if not profile.get("resume"):
        flash("Upload a resume first.", "error")
        return redirect(url_for("resume"))
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], profile["resume"])
    text   = extract_resume_text(filepath)
    result = analyze_resume(text)
    return render_template("resume_analysis.html", result=result, profile=profile)

@app.route("/delete_resume", methods=["POST"])
def delete_resume():
    profile = session.get("profile", {})
    if profile.get("resume"):
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], profile["resume"])
        if os.path.exists(filepath):
            os.remove(filepath)
        profile.pop("resume", None)
        profile.pop("resume_original", None)
        session["profile"] = profile
        flash("Resume deleted successfully!", "success")
    return redirect(url_for("resume"))

@app.route("/companies")
def companies():
    inputs  = session.get("inputs", {})
    eligible = session.get("eligible", [])
    selected = request.args.get("company", "")
    company_detail = None
    if selected:
        rows = company_df[company_df["Company"].str.lower() == selected.lower()]
        if not rows.empty:
            row = rows.iloc[0]
            company_detail = {
                "name":      row["Company"],
                "category":  row["Company Category"],
                "role":      row["Fresher Role Name"],
                "track":     row["Hiring Track"],
                "min_cgpa":  row["Minimum CGPA"],
                "core_skills":      row["Core Skills"],
                "preferred_skills": row["Preferred Skills"],
                "package":   row["Package Range"],
                "difficulty": row["Hiring Difficulty"],
                "rounds":    row["Interview Rounds"],
            }
    return render_template("companies.html",
                           companies=company_df.to_dict("records"),
                           eligible=eligible, inputs=inputs,
                           company_detail=company_detail, selected=selected)

# ─── NEW: Skill Gap Analysis ───────────────────────────────────────────────────
@app.route("/skill-gap")
def skill_gap():
    profile = session.get("profile", {})
    inputs  = session.get("inputs", {})
    cgpa        = inputs.get("cgpa", profile.get("cgpa", 7.0))
    coding      = inputs.get("coding", profile.get("coding", 60))
    comm        = inputs.get("comm", profile.get("comm", 60))
    internships = inputs.get("internships", profile.get("internships", 0))
    projects    = inputs.get("projects", profile.get("projects", 0))
    certs       = inputs.get("certs", profile.get("certs", 0))
    student_skills = profile.get("skills", "")
    target_role    = request.args.get("role", "Software Developer")

    roles = predict_roles(cgpa, coding, comm, internships, projects, certs, student_skills)
    gap   = get_skill_gap(student_skills, target_role)

    return render_template("skill_gap.html",
                           roles=roles, gap=gap, target_role=target_role,
                           industry_skills=INDUSTRY_SKILLS, profile=profile,
                           inputs=inputs)

# ─── NEW: Career Roadmap ───────────────────────────────────────────────────────
@app.route("/roadmap")
def roadmap():
    profile = session.get("profile", {})
    inputs  = session.get("inputs", {})
    cgpa        = inputs.get("cgpa", profile.get("cgpa", 7.0))
    coding      = inputs.get("coding", profile.get("coding", 60))
    internships = inputs.get("internships", profile.get("internships", 0))
    projects    = inputs.get("projects", profile.get("projects", 0))
    certs       = inputs.get("certs", profile.get("certs", 0))
    target_role = request.args.get("role", "Software Developer")
    score       = session.get("score", placement_score(cgpa, coding, inputs.get("comm", 60), internships, projects, certs))

    months = generate_roadmap(cgpa, coding, internships, projects, certs, target_role)
    weaknesses = get_weaknesses(cgpa, coding, inputs.get("comm", 60), internships, projects, certs)

    return render_template("roadmap.html",
                           months=months, target_role=target_role,
                           score=score, weaknesses=weaknesses,
                           roles=list(ROLE_THRESHOLDS.keys()), profile=profile)

# ─── NEW: Interview Prep ───────────────────────────────────────────────────────
@app.route("/interview-prep")
def interview_prep():
    profile = session.get("profile", {})
    topic = request.args.get("topic", "hr")
    questions = INTERVIEW_QUESTIONS.get(topic, INTERVIEW_QUESTIONS["hr"])
    return render_template("interview_prep.html",
                           questions=questions, topic=topic,
                           topics=list(INTERVIEW_QUESTIONS.keys()),
                           profile=profile)

# ── API endpoints ───────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data        = request.get_json()
    cgpa        = float(data.get("cgpa", 0))
    coding      = int(data.get("coding", 0))
    comm        = int(data.get("comm", 0))
    internships = int(data.get("internships", 0))
    projects    = int(data.get("projects", 0))
    certs       = int(data.get("certs", 0))
    results  = predict_placement(cgpa, coding, comm, internships, projects, certs)
    eligible = get_eligible_companies(cgpa, coding, comm, internships, projects, certs)
    score    = placement_score(cgpa, coding, comm, internships, projects, certs)
    weaknesses = get_weaknesses(cgpa, coding, comm, internships, projects, certs)
    return jsonify({"results": results, "eligible_count": len(eligible), "score": score, "weaknesses": weaknesses})

@app.route("/api/company/<name>")
def api_company(name):
    rows = company_df[company_df["Company"].str.lower() == name.lower()]
    if rows.empty:
        return jsonify({"error": "Not found"}), 404
    return jsonify(rows.to_dict("records"))

@app.route("/api/skill-gap", methods=["POST"])
def api_skill_gap():
    data = request.get_json()
    gap  = get_skill_gap(data.get("skills", ""), data.get("role", "Software Developer"))
    return jsonify(gap)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
