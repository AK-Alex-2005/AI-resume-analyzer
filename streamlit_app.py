"""
Resume Analyzer - Streamlit Web Interface
Interactive dashboard for resume analysis with visualizations
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from resume_analyzer import ResumeAnalyzer
import tempfile
import os

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 30px;
    }
    .score-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .skill-badge {
        display: inline-block;
        background-color: #1f77b4;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        margin: 5px 5px 5px 0;
        font-size: 12px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("---")

# Mode selection
mode = st.sidebar.radio(
    "Select Mode",
    ["Single Resume", "Batch Analysis", "Job Matcher"],
    help="Choose how you want to analyze resumes"
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Resume Analyzer** uses HuggingFace transformers to extract "
    "skills, education, experience, and provide scoring insights."
)

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

if 'analyzer' not in st.session_state:
    with st.spinner("🚀 Loading HuggingFace models..."):
        st.session_state.analyzer = ResumeAnalyzer()
    st.success("✅ Models loaded!")

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None

if 'batch_results' not in st.session_state:
    st.session_state.batch_results = []

analyzer = st.session_state.analyzer

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_score_gauge(score):
    """Create a gauge chart for resume score"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Resume Score"},
        delta={'reference': 70},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "#ff6b6b"},
                {'range': [30, 60], 'color': "#ffd93d"},
                {'range': [60, 80], 'color': "#6bcf7f"},
                {'range': [80, 100], 'color': "#4d96ff"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=400)
    return fig


def create_skills_chart(skills):
    """Create a bar chart for skills by category"""
    categories = []
    counts = []
    
    for category, skill_list in skills.items():
        if skill_list:
            categories.append(category.capitalize())
            counts.append(len(skill_list))
    
    fig = px.bar(
        x=categories,
        y=counts,
        labels={'x': 'Skill Category', 'y': 'Number of Skills'},
        title='Skills Distribution',
        color=counts,
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=400, showlegend=False)
    return fig


def create_score_breakdown(breakdown):
    """Create a pie chart for score breakdown"""
    fig = px.pie(
        values=list(breakdown.values()),
        names=[k.capitalize() for k in breakdown.keys()],
        title='Score Breakdown',
        color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    )
    fig.update_layout(height=400)
    return fig


def display_results(results):
    """Display analysis results in a formatted way"""
    
    # Header
    st.markdown(f"## 📊 Analysis Report")
    st.markdown(f"**File:** {results.get('file', 'Unknown')}")
    
    # Score Section
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Overall Score",
            f"{results.get('total_score', 0)}/100",
            delta=f"{results.get('total_score', 0)-70}"
        )
    
    with col2:
        total_skills = sum(len(v) for v in results.get('skills', {}).values())
        st.metric("Technical Skills Found", total_skills)
    
    with col3:
        st.metric(
            "Education Qualifications",
            len(results.get('education', []))
        )
    
    # Visualizations
    st.markdown("### 📈 Score Visualization")
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(
            create_score_gauge(results.get('total_score', 0)),
            use_container_width=True
        )
    
    with col2:
        st.plotly_chart(
            create_score_breakdown(results.get('score_breakdown', {})),
            use_container_width=True
        )
    
    # Skills Section
    if results.get('skills'):
        st.markdown("### 💻 Technical Skills")
        
        skills_data = {
            'Category': [],
            'Skills': [],
            'Count': []
        }
        
        for category, skill_list in results['skills'].items():
            if skill_list:
                skills_data['Category'].append(category.capitalize())
                skills_data['Skills'].append(', '.join(skill_list))
                skills_data['Count'].append(len(skill_list))
        
        if skills_data['Category']:
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(
                    create_skills_chart(results['skills']),
                    use_container_width=True
                )
            
            with col2:
                st.dataframe(
                    pd.DataFrame(skills_data),
                    use_container_width=True,
                    hide_index=True
                )
    
    # Entities Section
    if results.get('entities'):
        st.markdown("### 👤 Extracted Information")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if results['entities'].get('persons'):
                st.write("**Name(s):**")
                for name in set(results['entities']['persons']):
                    st.write(f"• {name}")
        
        with col2:
            if results['entities'].get('organizations'):
                st.write("**Companies:**")
                for org in set(results['entities']['organizations']):
                    st.write(f"• {org}")
        
        with col3:
            if results['entities'].get('locations'):
                st.write("**Locations:**")
                for loc in set(results['entities']['locations']):
                    st.write(f"• {loc}")
    
    # Experience Section
    if results.get('experience'):
        st.markdown("### 💼 Experience & Titles")
        for title in set(results['experience']):
            st.write(f"✓ {title}")
    
    # Education Section
    if results.get('education'):
        st.markdown("### 🎓 Education")
        for edu in set(results['education']):
            st.write(f"✓ {edu}")
    
    # Recommendations Section
    st.markdown("### 🎯 Recommendations")
    for i, rec in enumerate(results.get('recommendations', []), 1):
        st.info(f"{i}. {rec}")


def display_comparison_chart(results_list):
    """Display comparison chart for batch analysis"""
    if not results_list:
        st.warning("No results to compare")
        return
    
    comparison_data = {
        'Resume': [r.get('file', 'Unknown').split('/')[-1] for r in results_list],
        'Score': [r.get('total_score', 0) for r in results_list],
        'Skills': [sum(len(v) for v in r.get('skills', {}).values()) for r in results_list],
        'Education': [len(r.get('education', [])) for r in results_list]
    }
    
    df = pd.DataFrame(comparison_data)
    
    fig = px.bar(
        df,
        x='Resume',
        y=['Score', 'Skills', 'Education'],
        title='Resume Comparison',
        barmode='group',
        color_discrete_map={
            'Score': '#FF6B6B',
            'Skills': '#4ECDC4',
            'Education': '#45B7D1'
        }
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)


# ============================================================================
# SINGLE RESUME MODE
# ============================================================================

if mode == "Single Resume":
    st.markdown("<h1 class='main-header'>📄 Resume Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("Upload your resume (PDF or TXT) to get insights on your skills, experience, and recommendations for improvement.")
    
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=['pdf', 'txt'],
        help="Supported formats: PDF, TXT"
    )
    
    if uploaded_file:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_file_path = tmp_file.name
        
        try:
            # Analyze resume
            with st.spinner("🔍 Analyzing resume..."):
                results = analyzer.analyze_resume(tmp_file_path)
                st.session_state.analysis_results = results
            
            st.success("✅ Analysis complete!")
            
            # Display results
            display_results(results)
            
            # Download results as JSON
            import json
            json_str = json.dumps(results, indent=2)
            st.download_button(
                label="📥 Download Analysis as JSON",
                data=json_str,
                file_name="resume_analysis.json",
                mime="application/json"
            )
        
        except Exception as e:
            st.error(f"❌ Error analyzing resume: {e}")
        
        finally:
            # Clean up temp file
            os.unlink(tmp_file_path)


# ============================================================================
# BATCH ANALYSIS MODE
# ============================================================================

elif mode == "Batch Analysis":
    st.markdown("<h1 class='main-header'>📊 Batch Resume Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("Upload multiple resumes to compare and analyze them together.")
    
    st.markdown("---")
    
    # Multiple file upload
    uploaded_files = st.file_uploader(
        "Upload Multiple Resumes",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="You can upload multiple PDF or TXT files"
    )
    
    if uploaded_files:
        if st.button("🚀 Analyze All Resumes", use_container_width=True):
            batch_results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {idx+1}/{len(uploaded_files)}: {uploaded_file.name}")
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_file_path = tmp_file.name
                
                try:
                    results = analyzer.analyze_resume(tmp_file_path)
                    batch_results.append(results)
                except Exception as e:
                    st.warning(f"⚠️ Error analyzing {uploaded_file.name}: {e}")
                finally:
                    os.unlink(tmp_file_path)
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            st.session_state.batch_results = batch_results
            status_text.text(f"✅ Completed analyzing {len(batch_results)} resumes!")
        
        # Display batch results
        if st.session_state.batch_results:
            st.markdown("---")
            st.markdown("### 📊 Batch Analysis Results")
            
            # Comparison chart
            display_comparison_chart(st.session_state.batch_results)
            
            # Individual results
            st.markdown("### 📄 Individual Results")
            
            for result in st.session_state.batch_results:
                with st.expander(f"📋 {result.get('file', 'Unknown').split('/')[-1]}"):
                    display_results(result)
            
            # Export results
            import json
            json_str = json.dumps(st.session_state.batch_results, indent=2)
            st.download_button(
                label="📥 Download All Results as JSON",
                data=json_str,
                file_name="batch_analysis_results.json",
                mime="application/json",
                use_container_width=True
            )


# ============================================================================
# JOB MATCHER MODE
# ============================================================================

elif mode == "Job Matcher":
    st.markdown("<h1 class='main-header'>🎯 Job Requirement Matcher</h1>", unsafe_allow_html=True)
    st.markdown("Upload your resume and specify job requirements to see how well you match.")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📄 Your Resume")
        uploaded_file = st.file_uploader(
            "Upload Resume",
            type=['pdf', 'txt'],
            key="job_matcher_resume"
        )
    
    with col2:
        st.markdown("### 💼 Job Requirements")
        st.markdown("Enter required skills (comma-separated):")
        job_skills = st.text_area(
            "Required Skills",
            placeholder="e.g., Python, Django, PostgreSQL, AWS, Docker",
            height=150,
            label_visibility="collapsed"
        )
    
    if uploaded_file and job_skills:
        if st.button("🔍 Check Match", use_container_width=True):
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                tmp_file_path = tmp_file.name
            
            try:
                # Analyze resume
                with st.spinner("Analyzing..."):
                    results = analyzer.analyze_resume(tmp_file_path)
                
                # Parse job requirements
                required_skills = [s.strip().lower() for s in job_skills.split(',')]
                
                # Get resume skills
                resume_skills = set()
                for category, skills in results['skills'].items():
                    resume_skills.update([s.lower() for s in skills])
                
                # Calculate match
                required_set = set(required_skills)
                matched = resume_skills.intersection(required_set)
                missing = required_set - matched
                extra = resume_skills - required_set
                
                match_percentage = (len(matched) / len(required_set) * 100) if required_set else 0
                
                # Display results
                st.markdown("---")
                st.markdown("### 📊 Match Results")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Match %", f"{match_percentage:.1f}%")
                with col2:
                    st.metric("Matched Skills", len(matched))
                with col3:
                    st.metric("Missing Skills", len(missing))
                
                st.markdown("---")
                
                # Matched skills
                if matched:
                    st.success(f"✅ **Matched Skills ({len(matched)})**")
                    cols = st.columns(3)
                    for i, skill in enumerate(sorted(matched)):
                        with cols[i % 3]:
                            st.write(f"• {skill.capitalize()}")
                
                # Missing skills
                if missing:
                    st.warning(f"⚠️ **Missing Skills ({len(missing)})**")
                    cols = st.columns(3)
                    for i, skill in enumerate(sorted(missing)):
                        with cols[i % 3]:
                            st.write(f"• {skill.capitalize()}")
                
                # Extra skills
                if extra:
                    st.info(f"💡 **Bonus Skills You Have ({len(extra)})**")
                    cols = st.columns(3)
                    for i, skill in enumerate(sorted(extra)):
                        with cols[i % 3]:
                            st.write(f"• {skill.capitalize()}")
                
                # Recommendation
                st.markdown("---")
                if match_percentage >= 80:
                    st.success("🎉 Excellent match! You're well qualified for this role.")
                elif match_percentage >= 60:
                    st.info("👍 Good match! You have most required skills.")
                elif match_percentage >= 40:
                    st.warning("📚 You're partially qualified. Consider upskilling in the missing areas.")
                else:
                    st.error("❌ You need to develop more required skills before applying.")
            
            except Exception as e:
                st.error(f"❌ Error: {e}")
            
            finally:
                os.unlink(tmp_file_path)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 12px;'>"
    "Resume Analyzer v1.0 | Powered by HuggingFace Transformers<br>"
    "Built for fresher job seekers preparing for IT interviews"
    "</div>",
    unsafe_allow_html=True
)
