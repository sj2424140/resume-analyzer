import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- SKILL DATABASE ----------------
SKILLS_DB = [
    "python", "java", "sql", "mysql", "mongodb",
    "machine learning", "deep learning",
    "html", "css", "javascript", "flask", "django",
    "react", "node.js", "nodejs",
    "data analysis", "excel",
    "communication", "teamwork",
    "rest api","restful apis"
    "oop", "dbms", "dsa",
    "problem solving", "authentication", "security"
]

# ---------------- NORMALIZE TEXT ----------------
def clean_text(text):
    text = str(text).lower()

    # convert symbols
    text = text.replace("node.js", "nodejs")
    text = text.replace("restful apis", "rest api")
    text = text.replace("restful api", "rest api")
    text = text.replace("rest apis", "rest api")
    text = text.replace("problem-solving", "problem solving")

    # remove special characters
    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

# ---------------- EXTRACT SKILLS ----------------
def extract_skills(text):

    found = []

    for skill in SKILLS_DB:

        normalized_skill = clean_text(skill)

        if normalized_skill in text:
            found.append(skill)

    return sorted(list(set(found)))

# ---------------- MAIN ATS FUNCTION ----------------
def analyze_resume(resume_text, job_desc):

    # -------- CLEAN --------
    resume_clean = clean_text(resume_text)
    job_clean = clean_text(job_desc)

    # -------- HANDLE EMPTY --------
    if not resume_clean or not job_clean:
        return {
            "score": 0,
            "present_skills": [],
            "matched_skills": [],
            "missing_skills": [],
            "suggestions": ["Resume or Job Description is empty."]
        }

    # -------- SKILLS --------
    resume_skills = extract_skills(resume_clean)
    job_skills = extract_skills(job_clean)

    matched_skills = sorted(list(set(resume_skills) & set(job_skills)))

    missing_skills = sorted(
        list(set(job_skills) - set(matched_skills))
    )

    # -------- SKILL SCORE --------
    if len(job_skills) > 0:
        skill_score = (len(matched_skills) / len(job_skills)) * 100
    else:
        skill_score = 0

    # -------- TEXT SIMILARITY --------
    vectorizer = TfidfVectorizer(stop_words='english')

    vectors = vectorizer.fit_transform([
        resume_clean,
        job_clean
    ])

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0] * 100

    # -------- FINAL SCORE --------
    score = round((skill_score * 0.7) + (similarity * 0.3), 2)

    # -------- SUGGESTIONS --------
    suggestions = []

    if score < 40:
        suggestions.append(" Low match: Your resume does not fit the job well")
        suggestions.append(" Update your resume based on the job description")

    elif score < 70:
        suggestions.append(" Moderate match: You meet some requirements")
        suggestions.append(" Add more relevant experience and keywords")

    else:
        suggestions.append(" Strong match: Your resume fits the job well")

    # -------- MISSING SKILLS --------
    if missing_skills:
        suggestions.append(" Missing Skills:")
        suggestions.append(", ".join(missing_skills))

    else:
        suggestions.append(" You have all important skills for this job")

    # -------- ADDITIONAL IMPROVEMENTS --------
    if len(present_skills := resume_skills) < 5:
        suggestions.append(" Add more technical skills to strengthen your resume")

    if "communication" not in present_skills:
        suggestions.append(" Add soft skills like communication and teamwork")

    if score > 85 and not missing_skills:
        suggestions.append(" Excellent! Your resume is highly optimized")

    # -------- OUTPUT --------
    return {
        "score": score,
        "present_skills": present_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "suggestions": suggestions
    }