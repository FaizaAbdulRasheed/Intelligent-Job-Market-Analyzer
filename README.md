# Intelligent Job Market Analyzer 🚀

A full-stack Data Science application that reverse-engineers hiring trends. It analyzes job market data to predict salaries, identify top skills, and score resumes against real job descriptions using NLP.

## 📊 Features
* **Market Intelligence Dashboard:** Visualizes top skills and salary trends using Plotly.
* **Salary Prediction Engine:** Uses Random Forest Regressor to estimate market value based on experience and location.
* **Smart ATS Resume Scorer:** Uses NLP (TF-IDF & Entity Extraction) to compare resumes against real job descriptions and identify missing keywords.
* **Automated Data Pipeline:** Cleans and ingests raw CSV data into a SQLite warehouse.

## 🛠️ Tech Stack
* **Python** (Core Logic)
* **Streamlit** (Frontend UI)
* **SQLite** (Database)
* **Scikit-Learn** (Machine Learning & NLP)
* **Plotly** (Interactive Visualizations)
* **Pandas** (Data Manipulation)

## ⚡ How to Run Locally
1.  Clone the repository:
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Job-Market-Analyzer.git](https://github.com/YOUR_USERNAME/Job-Market-Analyzer.git)
    ```
2.  Install dependencies:
    ```bash
    pip install pandas numpy scikit-learn plotly streamlit
    ```
3.  Build the Database:
    ```bash
    python 1_data_pipeline.py
    ```
4.  Launch the Dashboard:
    ```bash
    streamlit run 2_dashboard.py
    ```