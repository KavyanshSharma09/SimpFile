import sqlite3
from pathlib import Path
from app.config import DATABASE_URL
import json

def get_db_path():
    if DATABASE_URL.startswith("sqlite:///"):
        db_path = DATABASE_URL.removeprefix("sqlite:///")
        return Path(db_path)
    else:
        raise ValueError("DATABASE_URL is not a valid SQLite URL.")

def get_connection():
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            doc_type TEXT,
            doc_date TEXT,
            entities TEXT,
            key_terms TEXT,
            summary TEXT,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

def insert_document(filename,stored_path,file_ext,file_size,doc_type,doc_date,entities,key_terms,summary, confidence,created_at):
        entities_json = json.dumps(entities)
        key_terms_json = json.dumps(key_terms)
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO documents (filename, doc_type, doc_date, entities, key_terms, summary, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (filename, doc_type, doc_date, entities_json, key_terms_json, summary, confidence, created_at))
        conn.commit()
        doc_id = cursor.lastrowid
        conn.close()
        return doc_id

def get_document_by_id(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM documents WHERE id = ?', (doc_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def list_documents():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM documents order by id DESC')
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]




