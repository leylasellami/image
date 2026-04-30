import sqlite3
import os
from datetime import datetime


def get_db_connection(config):
    conn = sqlite3.connect(config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn


def init_db(config):
    conn = get_db_connection(config)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            analysis_type TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            result TEXT,
            heatmap_path TEXT,
            report_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            level TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()


def get_all_analyses(config):
    conn = get_db_connection(config)
    analyses = conn.execute(
        'SELECT * FROM analyses ORDER BY created_at DESC'
    ).fetchall()
    conn.close()
    return analyses


def get_analysis_by_id(config, analysis_id):
    conn = get_db_connection(config)
    analysis = conn.execute(
        'SELECT * FROM analyses WHERE id = ?', (analysis_id,)
    ).fetchone()
    conn.close()
    return analysis


def create_analysis(config, filename, original_filename, analysis_type):
    conn = get_db_connection(config)
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO analyses (filename, original_filename, analysis_type) VALUES (?, ?, ?)',
        (filename, original_filename, analysis_type)
    )
    conn.commit()
    analysis_id = cursor.lastrowid
    conn.close()
    return analysis_id
