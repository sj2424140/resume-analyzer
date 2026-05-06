import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- SKILL DATABASE ----------------
SKILLS_DB = [
    "python", "java", "sql", "machine learning", "deep learning",
    "html", "css", "javascript", "flask", "django", "react",
    "data analysis", "excel", "communication", "teamwork"
]

# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------- EXTRACT SKILLS ----------------
def extract_skills(text):
    words = set(text.split())
    found = []

    for skill in SKILLS_DB:
        skill_words = skill.split()

        if len(skill_words) > 1:
            if skill in text:
                found.append(skill)
        else:
            if skill in words:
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
            "suggestions": ["⚠️ Resume or job description is empty."]
        }

    # -------- SCORE --------
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([resume_clean, job_clean])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    score = round(similarity * 100, 2)

    # -------- SKILLS --------
    resume_skills = extract_skills(resume_clean)
    job_skills = extract_skills(job_clean)

    matched_skills = sorted(list(set(resume_skills) & set(job_skills)))
    missing_skills = sorted([skill for skill in job_skills if skill not in matched_skills])
    present_skills = resume_skills

    # -------- IMPROVED SUGGESTIONS --------
    suggestions = []

    # 🎯 Score Feedback
    if score < 40:
        suggestions.append("❗ Low match: Your resume does not fit the job well")
        suggestions.append("👉 You should carefully read the job description and update your resume")

    elif score < 70:
        suggestions.append("⚠️ Medium match: You meet some requirements")
        suggestions.append("👉 Improve by adding missing skills and relevant experience")

    else:
        suggestions.append("✅ Strong match: Your resume fits the job well")

    # 🔧 Missing Skills → Actionable Steps
    if missing_skills:
        suggestions.append("🚨 Important: You are missing these key skills:")
        suggestions.append("➡ " + ", ".join(missing_skills))

        suggestions.append("👉 What you should do:")
        suggestions.append("• Learn these skills (YouTube / Courses)")
        suggestions.append("• Add them in your resume Skills section")
        suggestions.append("• Create 1–2 projects using these skills")
        suggestions.append("• Mention them in experience/projects section")

    else:
        suggestions.append("🎯 You have all important skills for this job")

    # 📈 Improve Resume Strength
    if len(present_skills) < 5:
        suggestions.append("📌 Add more technical skills (minimum 5+ recommended)")

    # 💡 Soft Skills
    if "communication" not in present_skills:
        suggestions.append("🗣️ Add soft skills like communication and teamwork")

    # 🏆 Excellent Resume
    if score > 85 and not missing_skills:
        suggestions.append("🎉 Excellent! Your resume is highly optimized")

    # -------- OUTPUT --------
    return {
        "score": score,
        "present_skills": present_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "suggestions": suggestions
    }