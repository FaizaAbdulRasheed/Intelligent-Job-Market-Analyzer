from flask import Flask, jsonify, request
import sqlite3
import pandas as pd

app = Flask(__name__)
DB_NAME = "job_market.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def home():
    return jsonify({"message": "Job Analyzer API is Running!"})

@app.route('/jobs', methods=['GET'])
def get_jobs():
    """API to fetch top 10 jobs"""
    conn = get_db_connection()
    jobs = conn.execute('SELECT * FROM jobs LIMIT 10').fetchall()
    conn.close()
    
    # Convert to list of dicts
    jobs_list = [dict(ix) for ix in jobs]
    return jsonify(jobs_list)

@app.route('/stats', methods=['GET'])
def get_stats():
    """API to get market statistics"""
    conn = get_db_connection()
    df = pd.read_sql("SELECT * FROM jobs", conn)
    conn.close()
    
    stats = {
        "total_jobs": len(df),
        "avg_salary": round(df['estimated_salary'].mean(), 2),
        "top_skills": pd.Series(', '.join(df['skills'].dropna()).split(', ')).mode()[0]
    }
    return jsonify(stats)

if __name__ == '__main__':
    app.run(debug=True, port=5000)