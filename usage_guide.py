"""
Resume Analyzer - Usage Guide
==============================

This guide shows how to use the Resume Analyzer with HuggingFace
"""

from resume_analyzer import ResumeAnalyzer

# ============================================================================
# BASIC USAGE
# ============================================================================

# 1. Initialize the analyzer
analyzer = ResumeAnalyzer()

# 2. Analyze a resume (PDF or TXT)
results = analyzer.analyze_resume("path/to/your/resume.pdf")

# 3. Display results
analyzer.print_analysis(results)


# ============================================================================
# WORKING WITH RESULTS PROGRAMMATICALLY
# ============================================================================

# Access individual components:

# Overall score
print(f"Resume Score: {results['total_score']}/100")

# Get all skills by category
all_skills = results['skills']
print(f"Programming Languages: {all_skills.get('programming', [])}")
print(f"Web Technologies: {all_skills.get('web', [])}")
print(f"Databases: {all_skills.get('databases', [])}")
print(f"Cloud/DevOps: {all_skills.get('cloud', [])}")
print(f"Data Science: {all_skills.get('data', [])}")

# Get recommendations
recommendations = results['recommendations']
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")

# Get extracted entities
name = results['entities'].get('persons', ['Not found'])[0]
companies = results['entities'].get('organizations', [])
locations = results['entities'].get('locations', [])

print(f"Candidate Name: {name}")
print(f"Previous Companies: {', '.join(companies)}")
print(f"Locations: {', '.join(locations)}")


# ============================================================================
# BATCH PROCESSING MULTIPLE RESUMES
# ============================================================================

import os
import json

def analyze_multiple_resumes(directory):
    """Analyze all resumes in a directory"""
    analyzer = ResumeAnalyzer()
    results_list = []
    
    for filename in os.listdir(directory):
        if filename.endswith(('.pdf', '.txt')):
            filepath = os.path.join(directory, filename)
            try:
                results = analyzer.analyze_resume(filepath)
                results_list.append(results)
                analyzer.print_analysis(results)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    
    # Save results to JSON
    with open('analysis_results.json', 'w') as f:
        json.dump(results_list, f, indent=2)
    
    return results_list


# Usage:
# analyze_multiple_resumes('./resumes/')


# ============================================================================
# FILTERING AND RANKING RESUMES
# ============================================================================

def rank_resumes_by_score(results_list):
    """Rank resumes by their scores"""
    sorted_resumes = sorted(
        results_list,
        key=lambda x: x['total_score'],
        reverse=True
    )
    
    for rank, result in enumerate(sorted_resumes, 1):
        print(f"{rank}. {result['file']} - Score: {result['total_score']}")
    
    return sorted_resumes


def find_resumes_with_skill(results_list, skill):
    """Find all resumes containing a specific skill"""
    matching_resumes = []
    
    for result in results_list:
        for category, skills in result['skills'].items():
            if skill.lower() in [s.lower() for s in skills]:
                matching_resumes.append(result['file'])
                break
    
    return matching_resumes


# Usage:
# resumes = analyze_multiple_resumes('./resumes/')
# ranked = rank_resumes_by_score(resumes)
# python_devs = find_resumes_with_skill(resumes, 'python')
# print(f"Resumes with Python: {python_devs}")


# ============================================================================
# ADVANCED: CUSTOM SKILL MATCHING
# ============================================================================

def check_job_requirements(resume_results, required_skills):
    """Check if a resume meets job requirements"""
    resume_skills = set()
    
    for category, skills in resume_results['skills'].items():
        resume_skills.update([s.lower() for s in skills])
    
    required = set(s.lower() for s in required_skills)
    matched = resume_skills.intersection(required)
    missing = required - matched
    
    return {
        'matched_skills': list(matched),
        'missing_skills': list(missing),
        'match_percentage': (len(matched) / len(required) * 100) if required else 0
    }


# Usage:
# job_requirements = ['python', 'django', 'postgresql', 'aws']
# results = analyzer.analyze_resume('resume.pdf')
# match_info = check_job_requirements(results, job_requirements)
# print(f"Match: {match_info['match_percentage']:.1f}%")
# print(f"Matched: {match_info['matched_skills']}")
# print(f"Missing: {match_info['missing_skills']}")


# ============================================================================
# INSTALLATION & SETUP
# ============================================================================

"""
1. Install dependencies:
   pip install -r requirements.txt

2. First time setup (downloads HuggingFace models):
   python resume_analyzer.py

3. This will cache the models locally for future use

4. For GPU acceleration (recommended):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
"""


# ============================================================================
# FEATURES
# ============================================================================

"""
✓ PDF and Text file support
✓ Automatic skill extraction (Programming, Web, Databases, Cloud, Data Science)
✓ Named Entity Recognition (Names, Companies, Locations)
✓ Education qualification detection
✓ Work experience extraction
✓ Resume scoring (0-100)
✓ Intelligent recommendations
✓ Batch processing capability
✓ Job requirement matching
✓ HuggingFace transformer models
"""
