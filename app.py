

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from flask import Flask, render_template, request

app = Flask(__name__)

# Job database



@dataclass(frozen=True)
class Job:
    title: str
    level: str
    description: str
    skills: tuple[str, ...]
    qualifications: tuple[str, ...] = field(default_factory=tuple)


JOBS: list[Job] = [
    Job("Data Scientist", "Mid level",
        "Build predictive models, analyse large datasets and present insights to business teams.",
        ("python", "machine learning", "statistics", "pandas", "sql", "data visualization"),
        ("computer science", "statistics", "mathematics", "data science", "b.tech", "m.tech", "msc")),
    Job("Machine Learning Engineer", "Mid level",
        "Train, deploy and monitor machine learning models in production systems.",
        ("python", "machine learning", "deep learning", "tensorflow", "pytorch", "docker"),
        ("computer science", "artificial intelligence", "b.tech", "m.tech", "msc")),
    Job("Data Analyst", "Entry level",
        "Clean data, write queries and build dashboards that help teams make decisions.",
        ("sql", "excel", "power bi", "python", "data visualization", "statistics"),
        ("statistics", "mathematics", "commerce", "computer science", "bca", "bsc", "b.tech")),
    Job("Python Backend Developer", "Entry level",
        "Design REST APIs and server-side logic using Python web frameworks and databases.",
        ("python", "flask", "django", "sql", "rest api", "git"),
        ("computer science", "bca", "mca", "b.tech", "bsc")),
    Job("Frontend Developer", "Entry level",
        "Create responsive, accessible user interfaces for web applications.",
        ("html", "css", "javascript", "react", "git", "responsive design"),
        ("computer science", "bca", "b.tech", "design")),
    Job("Full Stack Developer", "Mid level",
        "Own features from the database to the browser using modern web technologies.",
        ("javascript", "react", "node.js", "sql", "html", "css", "git"),
        ("computer science", "bca", "mca", "b.tech")),
    Job("Java Developer", "Entry level",
        "Develop enterprise applications and microservices with Java and Spring.",
        ("java", "spring boot", "sql", "microservices", "git", "rest api"),
        ("computer science", "mca", "b.tech", "bca")),
    Job("DevOps Engineer", "Mid level",
        "Automate builds, deployments and infrastructure on cloud platforms.",
        ("linux", "docker", "kubernetes", "aws", "ci/cd", "git", "terraform"),
        ("computer science", "information technology", "b.tech", "mca")),
    Job("Cloud Engineer", "Mid level",
        "Design, migrate and secure cloud infrastructure for applications.",
        ("aws", "azure", "linux", "networking", "terraform", "python"),
        ("computer science", "information technology", "b.tech")),
    Job("Cybersecurity Analyst", "Entry level",
        "Monitor systems for threats, investigate incidents and harden security controls.",
        ("networking", "linux", "security", "siem", "python", "risk assessment"),
        ("computer science", "information technology", "b.tech", "cyber security")),
    Job("Mobile App Developer", "Entry level",
        "Build Android and iOS apps with great performance and polished design.",
        ("kotlin", "flutter", "dart", "android", "firebase", "git"),
        ("computer science", "bca", "b.tech", "mca")),
    Job("UI/UX Designer", "Entry level",
        "Research users, create wireframes and design intuitive product experiences.",
        ("figma", "user research", "wireframing", "prototyping", "design thinking", "css"),
        ("design", "fine arts", "computer science", "b.des")),
    Job("Digital Marketing Specialist", "Entry level",
        "Plan campaigns, grow traffic with SEO and measure results across channels.",
        ("seo", "content marketing", "google analytics", "social media", "email marketing", "copywriting"),
        ("marketing", "mba", "commerce", "mass communication", "bba")),
    Job("Business Analyst", "Mid level",
        "Gather requirements, map processes and connect business needs with technical teams.",
        ("requirements gathering", "sql", "excel", "communication", "process mapping", "power bi"),
        ("mba", "bba", "commerce", "b.tech", "economics")),
    Job("Financial Analyst", "Entry level",
        "Build financial models, track budgets and report on company performance.",
        ("excel", "financial modeling", "accounting", "forecasting", "budgeting", "sql"),
        ("commerce", "finance", "mba", "economics", "ca", "bcom")),
    Job("Accountant", "Entry level",
        "Maintain books of accounts, prepare statements and handle tax compliance.",
        ("accounting", "tally", "excel", "gst", "taxation", "bookkeeping"),
        ("commerce", "bcom", "mcom", "ca", "accounting")),
    Job("Human Resources Executive", "Entry level",
        "Recruit talent, support onboarding and keep employee processes running smoothly.",
        ("recruitment", "communication", "onboarding", "employee relations", "excel", "interviewing"),
        ("mba", "bba", "human resources", "psychology", "commerce")),
    Job("Software Tester (QA Engineer)", "Entry level",
        "Write test cases, automate checks and make sure releases are reliable.",
        ("manual testing", "selenium", "test cases", "sql", "python", "jira"),
        ("computer science", "bca", "b.tech", "mca")),
    Job("Embedded Systems Engineer", "Mid level",
        "Write firmware and integrate sensors and microcontrollers in electronic products.",
        ("c", "c++", "microcontrollers", "rtos", "embedded systems", "electronics"),
        ("electronics", "electrical", "b.tech", "m.tech", "ece", "eee")),
    Job("Civil Site Engineer", "Entry level",
        "Supervise construction sites, estimate quantities and ensure safety standards.",
        ("autocad", "site supervision", "estimation", "construction", "surveying", "project management"),
        ("civil engineering", "b.tech", "diploma", "civil")),
    Job("Teacher / Lecturer", "Entry level",
        "Plan lessons, teach students and assess their progress.",
        ("teaching", "communication", "lesson planning", "subject expertise", "mentoring", "presentation"),
        ("b.ed", "m.ed", "msc", "ma", "bsc", "education")),
]

# Common abbreviations/aliases so "ML" matches "machine learning", etc.
SYNONYMS: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "js": "javascript",
    "nodejs": "node.js",
    "node": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "tf": "tensorflow",
    "k8s": "kubernetes",
    "powerbi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "ai": "artificial intelligence",
    "cicd": "ci/cd",
    "restful api": "rest api",
    "apis": "rest api",
    "api": "rest api",
    "ui": "design",
    "ux": "user research",
    "springboot": "spring boot",
    "cpp": "c++",
    "sklearn": "machine learning",
    "scikit-learn": "machine learning",
    "tableau": "data visualization",
    "matplotlib": "data visualization",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#./]*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or that the to with i my "
    "am can good knowledge basic strong experience skills skill using use work".split()
)



# Text processing + TF-IDF



def normalize(text: str) -> str:
    """Lowercase text and expand known synonyms/abbreviations."""
    text = text.lower()
    for short, full in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<![a-z0-9+#.]){re.escape(short)}(?![a-z0-9+#])", full, text)
    return text


def tokenize(text: str) -> list[str]:
    tokens = (t.rstrip("./") for t in TOKEN_RE.findall(normalize(text)))
    return [t for t in tokens if t and t not in STOPWORDS]


def job_document(job: Job) -> str:
    # Skills are repeated so they weigh more than the free-text description.
    skills = " ".join(job.skills)
    return f"{job.title} {job.description} {skills} {skills}"


class Recommender:
    def __init__(self, jobs: list[Job]) -> None:
        self.jobs = jobs
        self.doc_tokens = [tokenize(job_document(j)) for j in jobs]
        n_docs = len(jobs)
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.idf = {t: math.log((1 + n_docs) / (1 + c)) + 1 for t, c in df.items()}
        self.doc_vectors = [self._vectorize(t) for t in self.doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        total = sum(tf.values()) or 1
        vec = {t: (c / total) * self.idf[t] for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(t, 0.0) for t, v in a.items())

    @staticmethod
    def _has_phrase(text: str, phrase: str) -> bool:
        return re.search(rf"(?<![a-z0-9+#]){re.escape(phrase)}(?![a-z0-9+#])", text) is not None

    def recommend(self, qualifications: str, skills: str, top_n: int = 6) -> list[dict]:
        profile_text = f"{skills} {skills} {qualifications}"
        profile_norm = normalize(profile_text)
        profile_vec = self._vectorize(tokenize(profile_text))
        qual_norm = normalize(qualifications)

        results: list[dict] = []
        for job, vec in zip(self.jobs, self.doc_vectors):
            similarity = self._cosine(profile_vec, vec)

            matched = [s for s in job.skills if self._has_phrase(profile_norm, s)]
            missing = [s for s in job.skills if s not in matched]
            overlap = len(matched) / len(job.skills)

            qual_hit = any(self._has_phrase(qual_norm, q) for q in job.qualifications)

            # Blend: semantic similarity 35%, skill overlap 55%, qualification fit 10%.
            score = 0.35 * min(similarity * 2.0, 1.0) + 0.55 * overlap + (0.10 if qual_hit else 0.0)
            results.append({
                "title": job.title,
                "level": job.level,
                "description": job.description,
                "matched": matched,
                "missing": missing,
                "qualification_fit": qual_hit,
                "score": round(min(score, 1.0) * 100),
            })

        results.sort(key=lambda r: (r["score"], len(r["matched"])), reverse=True)
        return [r for r in results if r["score"] > 0][:top_n]


recommender = Recommender(JOBS)


# Routes



@app.get("/")
def index():
    return render_template("index.html", error=None, form={}, job_count=len(JOBS))


@app.post("/recommend")
def recommend():
    name = request.form.get("name", "").strip()
    qualifications = request.form.get("qualifications", "").strip()
    skills = request.form.get("skills", "").strip()
    form = {"name": name, "qualifications": qualifications, "skills": skills}

    if not name or not skills:
        return render_template(
            "index.html", error="Enter your name and at least one skill to get recommendations.", form=form, job_count=len(JOBS)
        ), 400

    jobs = recommender.recommend(qualifications, skills)
    return render_template("result.html", name=name, qualifications=qualifications, skills=skills, jobs=jobs)


if __name__ == "__main__":
    app.run(debug=True)
