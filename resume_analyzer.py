"""
Resume Analyzer using HuggingFace
Extracts key information and provides resume insights
"""

import re
from typing import Dict, List, Tuple
from transformers import pipeline
import PyPDF2
import warnings
warnings.filterwarnings('ignore')


class ResumeAnalyzer:
    def __init__(self):
        """Initialize the Resume Analyzer with HuggingFace models"""
        print("Loading models...")
        
        # Named Entity Recognition for extracting entities
        self.ner_pipeline = pipeline(
            "ner",
            model="dslim/bert-base-multilingual-cased-ner",
            aggregation_strategy="simple"
        )
        
        # Zero-shot classification for skill categorization
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
        
        # Common IT skills to look for
        self.common_skills = {
            'programming': [
                'python', 'java', 'javascript', 'c++', 'c#', 'php', 'ruby', 'go',
                'rust', 'typescript', 'kotlin', 'scala', 'r', 'matlab'
            ],
            'web': [
                'html', 'css', 'react', 'angular', 'vue', 'django', 'flask',
                'nodejs', 'express', 'spring', 'asp.net', 'fastapi'
            ],
            'databases': [
                'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'cassandra',
                'dynamodb', 'elasticsearch', 'oracle'
            ],
            'cloud': [
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform',
                'jenkins', 'ci/cd', 'devops'
            ],
            'data': [
                'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch',
                'spark', 'hadoop', 'tableau', 'powerbi', 'machine learning',
                'deep learning', 'nlp'
            ]
        }
        
        print("Models loaded successfully!\n")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text()
            return text
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return None
    
    def extract_entities(self, text: str) -> Dict:
        """Extract named entities (names, locations, organizations)"""
        entities = self.ner_pipeline(text[:512])  # Limit to 512 tokens
        
        extracted = {
            'persons': [],
            'organizations': [],
            'locations': []
        }
        
        for entity in entities:
            entity_type = entity['entity_group']
            if entity_type == 'PER':
                extracted['persons'].append(entity['word'])
            elif entity_type == 'ORG':
                extracted['organizations'].append(entity['word'])
            elif entity_type == 'LOC':
                extracted['locations'].append(entity['word'])
        
        return extracted
    
    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """Extract technical skills from resume"""
        text_lower = text.lower()
        found_skills = {category: [] for category in self.common_skills}
        
        for category, skills in self.common_skills.items():
            for skill in skills:
                if skill in text_lower:
                    found_skills[category].append(skill)
        
        return found_skills
    
    def extract_experience(self, text: str) -> List[str]:
        """Extract work experience using pattern matching"""
        # Pattern to find years
        year_pattern = r'(20\d{2}|19\d{2})'
        years = re.findall(year_pattern, text)
        
        # Pattern for job titles (common ones)
        job_titles = [
            'Software Engineer', 'Developer', 'Data Scientist', 'Product Manager',
            'Designer', 'Manager', 'Consultant', 'Analyst', 'Architect', 'Lead',
            'Senior', 'Junior', 'Intern'
        ]
        
        found_titles = []
        for title in job_titles:
            if title.lower() in text.lower():
                found_titles.append(title)
        
        return found_titles
    
    def extract_education(self, text: str) -> List[str]:
        """Extract education details"""
        education_keywords = [
            'B.Tech', 'B.S.', 'BS', 'Bachelor', 'Master', 'M.Tech', 'M.S.',
            'MBA', 'PhD', 'Diploma', 'Associate', 'BCA', 'MCA'
        ]
        
        found_education = []
        for keyword in education_keywords:
            if keyword.lower() in text.lower():
                found_education.append(keyword)
        
        return found_education
    
    def calculate_resume_score(self, skills: Dict, education: List,
                              experience: List, entities: Dict) -> Tuple[float, Dict]:
        """Calculate a resume score based on various factors"""
        score = 0
        breakdown = {}
        
        # Skills scoring (40 points max)
        total_skills = sum(len(v) for v in skills.values())
        skills_score = min(40, total_skills * 2)
        score += skills_score
        breakdown['skills'] = skills_score
        
        # Education scoring (30 points max)
        education_score = min(30, len(education) * 10)
        score += education_score
        breakdown['education'] = education_score
        
        # Experience scoring (20 points max)
        experience_score = min(20, len(experience) * 5)
        score += experience_score
        breakdown['experience'] = experience_score
        
        # Entities scoring (10 points max)
        entity_count = sum(len(v) for v in entities.values())
        entities_score = min(10, entity_count)
        score += entities_score
        breakdown['entities'] = entities_score
        
        return score, breakdown
    
    def analyze_resume(self, file_path: str) -> Dict:
        """Complete resume analysis"""
        print(f"Analyzing resume: {file_path}\n")
        
        # Extract text
        if file_path.endswith('.pdf'):
            text = self.extract_text_from_pdf(file_path)
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        
        if not text:
            return {"error": "Could not extract text from resume"}
        
        # Perform analysis
        entities = self.extract_entities(text)
        skills = self.extract_skills(text)
        experience = self.extract_experience(text)
        education = self.extract_education(text)
        score, score_breakdown = self.calculate_resume_score(
            skills, education, experience, entities
        )
        
        # Compile results
        results = {
            'file': file_path,
            'total_score': score,
            'score_breakdown': score_breakdown,
            'entities': entities,
            'skills': {k: v for k, v in skills.items() if v},  # Only non-empty
            'experience': experience,
            'education': education,
            'recommendations': self._generate_recommendations(skills, education)
        }
        
        return results
    
    def _generate_recommendations(self, skills: Dict, education: List) -> List[str]:
        """Generate recommendations to improve resume"""
        recommendations = []
        
        if sum(len(v) for v in skills.values()) < 5:
            recommendations.append("Add more technical skills to strengthen your resume")
        
        if not any(skill for skill in skills.values()):
            recommendations.append("Include relevant technical skills for your target role")
        
        if not education:
            recommendations.append("Highlight your educational qualifications")
        
        if 'python' not in ' '.join(str(v) for v in skills.values()).lower():
            recommendations.append("Consider mentioning Python if applicable - it's in high demand")
        
        if not recommendations:
            recommendations.append("Resume looks good! Continue building relevant projects and skills.")
        
        return recommendations
    
    def print_analysis(self, results: Dict):
        """Pretty print the analysis results"""
        print("=" * 60)
        print("RESUME ANALYSIS REPORT")
        print("=" * 60)
        
        print(f"\nFile: {results.get('file', 'N/A')}")
        print(f"\nOverall Score: {results.get('total_score', 0)}/100")
        
        print("\nScore Breakdown:")
        for category, score in results.get('score_breakdown', {}).items():
            print(f"  • {category.capitalize()}: {score}")
        
        if results.get('entities'):
            print("\nExtracted Information:")
            if results['entities'].get('persons'):
                print(f"  • Name(s): {', '.join(set(results['entities']['persons']))}")
            if results['entities'].get('organizations'):
                print(f"  • Organizations: {', '.join(set(results['entities']['organizations']))}")
        
        if results.get('skills'):
            print("\nTechnical Skills Found:")
            for category, skill_list in results['skills'].items():
                if skill_list:
                    print(f"  • {category.capitalize()}: {', '.join(skill_list)}")
        
        if results.get('education'):
            print(f"\nEducation: {', '.join(set(results['education']))}")
        
        if results.get('experience'):
            print(f"\nJob Titles/Experience: {', '.join(set(results['experience']))}")
        
        print("\nRecommendations:")
        for i, rec in enumerate(results.get('recommendations', []), 1):
            print(f"  {i}. {rec}")
        
        print("\n" + "=" * 60)


# Main execution
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = ResumeAnalyzer()
    
    # Example usage
    resume_path = "sample_resume.pdf"  # Change to your resume path
    
    try:
        # Analyze resume
        results = analyzer.analyze_resume(resume_path)
        
        # Print results
        analyzer.print_analysis(results)
        
    except FileNotFoundError:
        print(f"Error: Resume file '{resume_path}' not found")
        print("Please provide a valid resume file path")
    except Exception as e:
        print(f"Error during analysis: {e}")
