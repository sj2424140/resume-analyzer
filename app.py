from ats_engine import analyze_resume
from flask import Flask, render_template, request, redirect, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import datetime
import os
import pickle

app = Flask(__name__)
app.secret_key = "ats_secret_key"

# ---------------- DATABASE ----------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ats.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# ---------------- UPLOAD FOLDER ----------------
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- LOAD ML MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- MODELS ----------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    score = db.Column(db.Float)
    job_desc = db.Column(db.Text)
    filename = db.Column(db.String(200))
    date = db.Column(db.DateTime, default=datetime.datetime.utcnow)

# ---------------- HOME ----------------
@app.route('/')
def home():
    return redirect('/login')

# ---------------- REGISTER ----------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = generate_password_hash(request.form['password'])

        if User.query.filter_by(username=username).first():
            return render_template('register.html', error="User already exists")

        user = User(username=username, password=password)
        db.session.add(user)
        db.session.commit()

        return redirect('/login')

    return render_template('register.html')

# ---------------- LOGIN ----------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session['user'] = username
            return redirect('/dashboard')

        return render_template('login.html', error="Invalid credentials")

    return render_template('login.html')

# ---------------- DASHBOARD ----------------
@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')

    history = History.query.filter_by(username=session['user']).order_by(History.date.desc()).all()
    return render_template('index.html', history=history)

# ---------------- DELETE HISTORY ----------------
@app.route('/history/delete/<int:record_id>', methods=['POST'])
def delete_history(record_id):
    if 'user' not in session:
        return redirect('/login')

    record = History.query.filter_by(id=record_id, username=session['user']).first()
    if record:
        db.session.delete(record)
        db.session.commit()

    return redirect('/dashboard')

# ---------------- ANALYZE ----------------
@app.route('/analyze', methods=['POST'])
def analyze():
    if 'user' not in session:
        return redirect('/login')

    job_desc = request.form.get('job_desc', '')
    resume_file = request.files.get('resume_file')

    filename = None
    text = ""

    if resume_file and resume_file.filename != "":
        filename = secure_filename(resume_file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        resume_file.save(save_path)

        # -------- PDF EXTRACTION --------
        if filename.endswith(".pdf"):
            try:
                import pdfplumber
                with pdfplumber.open(save_path) as pdf:
                    for page in pdf.pages:
                        text += page.extract_text() or ""
            except:
                import PyPDF2
                pdf = PyPDF2.PdfReader(save_path)
                for page in pdf.pages:
                    if page.extract_text():
                        text += page.extract_text()

        # -------- TXT SUPPORT --------
        elif filename.endswith(".txt"):
            with open(save_path, "r", encoding="utf-8") as f:
                text = f.read()

    # -------- EMPTY TEXT CHECK --------
    if not text.strip():
        return render_template("result.html", result={
            "score": 0,
            "present_skills": [],
            "matched_skills": [],
            "missing_skills": [],
            "suggestions": ["⚠️ Could not extract text from resume. Try another file."]
        }, decision="❌ Rejected")

    # -------- ATS ANALYSIS --------
    result = analyze_resume(text, job_desc)

    # -------- DECISION BASED ON SCORE --------
    if result['score'] < 40:
        decision = "❌ Rejected"
    else:
        decision = "✅ Selected"

    # -------- SAVE HISTORY --------
    record = History(
        username=session['user'],
        score=result['score'],
        job_desc=job_desc,
        filename=filename
    )

    db.session.add(record)
    db.session.commit()

    return render_template("result.html", result=result, decision=decision)

# ---------------- LOGOUT ----------------
@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# ---------------- INIT DB ----------------
with app.app_context():
    db.create_all()

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)