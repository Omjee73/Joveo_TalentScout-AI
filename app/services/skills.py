"""Deterministic skills intelligence service for TalentScout AI.

Provides skill canonicalization and frequency aggregation.

Uses LLM for contextual skill extraction, but Python for canonicalization
and frequency calculations. Each skill counted at most once per posting.
"""

from __future__ import annotations

from typing import List, Dict, Any, Set
import re


# Canonical skill mappings (skill_lower -> canonical_name)
CANONICAL_MAP: Dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "py": "Python",
    "python": "Python",
    "docker": "Docker",
    "aws": "AWS",
    "git": "Git",
    "java": "Java",
    "c++": "C++",
    "csharp": "C#",
    "excel": "Excel",
    "sql": "SQL",
    "spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "jenkins": "Jenkins",
    "linux": "Linux",
    "github": "GitHub",
    "gitlab": "GitLab",
    "azure": "Azure",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "react": "React",
    "node": "Node.js",
    "nginx": "Nginx",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "scikit-learn": "Scikit-learn",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "html": "HTML",
    "css": "CSS",
    "sql": "SQL",
    "python": "Python",
}


class SkillsEngine:
    """Skills canonicalization and frequency aggregation engine."""

    def extract_and_canonicalize(
        self,
        description: str,
        existing_skills: List[str] | None = None,
    ) -> List[str]:
        """Extract and canonicalize skills from a job description.

        Each skill is counted at most once per posting.

        Args:
            description: Job description text.
            existing_skills: Skills already identified in this posting
                (avoid re-counting).

        Returns:
            List of canonical skill names found in this posting.
        """
        if not description:
            return []

        existing_set = set(existing_skills or [])
        found_skills: List[str] = []
        seen_canonical: Set[str] = set()

        # Tokenize the description
        # Split on common delimiters and also on camelCase boundaries
        text = description.lower()

        # Split on common delimiters first
        tokens = re.split(r"[\s/.,;!]+", text)

        for token in tokens:
            # Strip punctuation and whitespace
            token = token.strip(".,;!()[]{}'\"/")
            if not token or len(token) < 2:
                continue

            # Check direct mapping
            canonical = CANONICAL_MAP.get(token)

            # If no direct match, check if token matches or partially matches
            # a canonical key (e.g., token is a substring of a longer skill)
            if not canonical:
                for map_key, map_value in CANONICAL_MAP.items():
                    # Check if canonical key is in token or token is in canonical key
                    if map_key in token or token in map_key:
                        canonical = map_value
                        break

            if canonical and canonical not in seen_canonical and canonical not in existing_set:
                seen_canonical.add(canonical)
                found_skills.append(canonical)

        return found_skills

    @staticmethod
    def compute_frequencies(
        postings_skills: List[List[str]],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute skill frequencies across postings.

        Each skill is counted at most once per posting (already ensured
        by the extraction function).

        Args:
            postings_skills: List where each element is a list of canonical
                skills from one posting.

        Returns:
            Dict mapping canonical skill name to {
                "posting_count": int,
                "percentage": float,
                "evidence_postings": int,
            }
        """
        total_postings = len(postings_skills)
        if total_postings == 0:
            return {}

        # Count each skill at most once per posting
        skill_counts: Dict[str, int] = {}
        skill_posting_indices: Dict[str, List[int]] = {}

        for posting_idx, skills in enumerate(postings_skills):
            for skill in skills:
                skill_counts[skill] = skill_counts.get(skill, 0) + 1
                if skill not in skill_posting_indices:
                    skill_posting_indices[skill] = []
                skill_posting_indices[skill].append(posting_idx)

        frequencies: Dict[str, Dict[str, Any]] = {}
        for skill, count in skill_counts.items():
            frequencies[skill] = {
                "posting_count": count,
                "percentage": round(count / total_postings * 100, 1),
                "evidence_postings": len(skill_posting_indices.get(skill, [])),
            }

        # Sort by posting count descending
        sorted_freqs = dict(
            sorted(frequencies.items(),
                   key=lambda x: x[1]["posting_count"],
                   reverse=True)
        )

        return sorted_freqs