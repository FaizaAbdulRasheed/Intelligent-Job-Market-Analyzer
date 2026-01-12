import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
# Import your custom parser
try:
    from advanced_parser import calculate_smart_score
except ImportError:
    st.error("Missing 'advanced_parser.py'")
    st.stop()

# --- APP CONFIG ---
st.set_page_config(
    page_title="Intelligent Job Market Analyzer", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

DB_NAME = "job_market.db"

# --- DATA LOADER ---
@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_NAME)
    try:
        df = pd.read_sql("SELECT * FROM jobs", conn)
        # CRITICAL: Force numbers again just to be safe
        df['experience_years'] = pd.to_numeric(df['experience_years'], errors='coerce').fillna(1.0)
        df['estimated_salary'] = pd.to_numeric(df['estimated_salary'], errors='coerce').fillna(5.0)
    except:
        return pd.DataFrame()
    finally:
        conn.close()
    return df

df = load_data()

if df.empty:
    st.error("Database is empty. Please run 'python 1_data_pipeline.py' first.")
    st.stop()

# --- SIDEBAR ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Market Dashboard", "Salary Estimator", "Smart Resume Matcher"])

# --- PAGE 1: DASHBOARD ---
if page == "Market Dashboard":
    st.title("📊 Job Market Trends")
    
    # 1. METRICS
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Jobs", len(df))
    c2.metric("Avg Market Salary", f"₹{df['estimated_salary'].mean():.2f} LPA")
    c3.metric("Top Hub", df['location'].mode()[0])
    
    # 2. CHARTS
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top In-Demand Skills")
        all_skills = ','.join(df['skills'].dropna().astype(str)).split(',')
        all_skills = [s.strip() for s in all_skills if s.strip()]
        
        if all_skills:
            counts = pd.Series(all_skills).value_counts().head(10).reset_index()
            counts.columns = ['Skill', 'Count']
            fig_bar = px.bar(counts, x='Count', y='Skill', orientation='h', color='Count')
            st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.subheader("Salary vs Experience Analysis")
        # Since we forced data to be valid, this graph will always show
        fig_scat = px.scatter(
            df, 
            x='experience_years', 
            y='estimated_salary', 
            color='location',
            size='estimated_salary',
            hover_data=['title', 'company'],
            opacity=0.7
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # 3. CLEAN TABLE
    st.markdown("### 📋 Job Listings")
    loc_filter = st.multiselect("Filter Location", df['location'].unique())
    
    view_df = df[df['location'].isin(loc_filter)] if loc_filter else df
    
    # Hide technical columns for display
    display_cols = ['title', 'company', 'location', 'experience_years', 'estimated_salary', 'skills']
    st.dataframe(view_df[display_cols], use_container_width=True)


# --- PAGE 2: SALARY ESTIMATOR ---
elif page == "Salary Estimator":
    st.title("💰 Salary Prediction Model")
    st.markdown("Uses **Random Forest Regression** to estimate market value.")
    
    model = RandomForestRegressor().fit(df[['experience_years']], df['estimated_salary'])
    
    c1, c2 = st.columns(2)
    exp_in = c1.slider("Years of Experience", 0.0, 15.0, 3.0)
    loc_in = c2.selectbox("Target Location", df['location'].unique())
    
    if st.button("Predict Salary"):
        base_pred = model.predict([[exp_in]])[0]
        # Heuristic adjustment for Tier 1 cities
        bonus = 2.0 if loc_in in ['Bengaluru', 'Mumbai', 'Gurugram'] else 0
        final = base_pred + bonus
        
        st.success(f"Estimated Salary Range: ₹{final-1:.2f} - ₹{final+1:.2f} LPA")


# --- PAGE 3: RESUME MATCHER ---
elif page == "Smart Resume Matcher":
    st.title("🚀 ATS Resume Scorer")
    st.markdown("Analyzes your resume against **ALL** jobs using NLP & Entity Extraction.")
    
    resume_text = st.text_area("Paste Resume Text", height=150)
    top_n = st.slider("Show Top Matches", 3, 20, 5)
    
    if st.button("Run Analysis"):
        if not resume_text:
            st.warning("Please paste a resume.")
        else:
            progress = st.progress(0)
            results = []
            total = len(df)
            
            for i, row in df.iterrows():
                # Update progress
                if i % 5 == 0: progress.progress((i + 1) / total)
                
                # Use Advanced Parser
                analysis = calculate_smart_score(resume_text, row['job_description'], row['skills'])
                
                results.append({
                    "title": row['title'],
                    "company": row['company'],
                    "location": row['location'],
                    "score": analysis['score'],
                    "missing": analysis['missing_skills'],
                    "matching": analysis['matching_skills'],
                    "url": row['job_url']
                })
            
            progress.progress(1.0)
            
            # Sort & Display
            results = sorted(results, key=lambda x: x['score'], reverse=True)
            
            st.subheader(f"Top {top_n} Recommendations")
            
            for res in results[:top_n]:
                with st.container():
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        color = "green" if res['score'] > 75 else "orange"
                        st.markdown(f"### {res['title']} <span style='color:{color}'>({res['score']}%)</span>", unsafe_allow_html=True)
                        st.caption(f"{res['company']} • {res['location']}")
                        
                        if res['matching']:
                            st.write(f"✅ **Matched:** {', '.join(res['matching'])}")
                        if res['missing']:
                            badges = "".join([f"<span style='background:#fff3cd;color:#856404;padding:2px 6px;margin:2px;border-radius:4px'>{s}</span>" for s in res['missing']])
                            st.markdown(f"⚠️ **Missing:** {badges}", unsafe_allow_html=True)
                    
                    with c2:
                        st.write("")
                        st.link_button("Apply Now", res['url'])
                    st.divider()