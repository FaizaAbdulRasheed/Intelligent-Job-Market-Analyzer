import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. THE SKILL DICTIONARY (Real-world ATS Database) ---
# Top firms use massive lists like this to scan resumes.
SKILL_DB = [
    # Languages
    "python", "r", "sql", "java", "scala", "c++", "sas", "matlab",
    # Libraries
    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "keras", 
    "pytorch", "matplotlib", "seaborn", "plotly", "opencv", "nltk", "spacy",
    # Cloud/DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git", "linux", 
    "databricks", "snowflake", "redshift", "bigquery",
    # Analytics/BI
    "tableau", "power bi", "looker", "excel", "spark", "hadoop", "hive",
    # Concepts
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "generative ai", "llm", "statistics", "mathematics",
    "a/b testing", "data mining", "data cleaning", "etl", "data engineering"
]

# Map synonyms (AI = Artificial Intelligence)
SYNONYMS = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "dl": "deep learning",
    "bi": "business intelligence",
    "nlp": "natural language processing",
    "js": "javascript",
    "aws": "amazon web services"
}

def extract_skills(text):
    """
    Scans text and pulls out known skills.
    Returns a Python Set of unique skills found.
    """
    if not text: return set()
    
    text = text.lower()
    # Replace synonyms first
    for abbr, full in SYNONYMS.items():
        # Using regex to ensure we match whole words (not "mail" matching "ai")
        text = re.sub(r'\b' + abbr + r'\b', full, text)
        
    found_skills = set()
    
    # Check for every skill in our DB
    for skill in SKILL_DB:
        if re.search(r'\b' + re.escape(skill) + r'\b', text):
            found_skills.add(skill)
            
    return found_skills

def calculate_smart_score(resume_text, job_desc, job_skills_tag):
    """
    Calculates a weighted score based on Skills + Context
    """
    # 1. Extract Skills from both sides
    resume_skills = extract_skills(resume_text)
    
    # Combine job description text and the tagged skills column
    full_job_text = (str(job_desc) + " " + str(job_skills_tag)).lower()
    job_target_skills = extract_skills(full_job_text)
    
    # 2. Calculate Skill Overlap (Jaccard Index)
    if not job_target_skills:
        skill_score = 0.5 # Fallback if job has no detectable skills
    else:
        # Intersection: Skills in both
        matching_skills = resume_skills.intersection(job_target_skills)
        # Score = Matches / Total Job Requirements
        skill_score = len(matching_skills) / len(job_target_skills)
    
    # 3. Calculate Context Similarity (TF-IDF)
    # This catches things not in our DB (Soft skills, domain knowledge)
    corpus = [resume_text, full_job_text]
    tfidf = TfidfVectorizer(stop_words='english')
    matrix = tfidf.fit_transform(corpus)
    context_score = cosine_similarity(matrix[0:1], matrix[1:])[0][0]
    
    # 4. Weighted Final Score
    # We give 70% weight to HARD SKILLS (Real World Approach)
    # We give 30% weight to Context
    final_score = (skill_score * 0.7) + (context_score * 0.3)
    
    # Normalize to 0-100 and boost slightly (ATS rarely gives 100%)
    final_percent = min(round(final_score * 100 * 1.2, 1), 98.0)
    
    return {
        "score": final_percent,
        "missing_skills": list(job_target_skills - resume_skills),
        "matching_skills": list(resume_skills.intersection(job_target_skills))
    }