"""
CardioRisk AI - Database Module
Unified SQLite & PostgreSQL patient record + QR capture sync storage.
"""
import json
from datetime import datetime
import os
from typing import Any, Optional, Dict, List

try:
    from backend.db_compat import (
        DB_PATH,
        db_execute,
        db_insert_returning_id,
        get_db_connection,
        is_postgres,
    )
except ImportError:
    from db_compat import (
        DB_PATH,
        db_execute,
        db_insert_returning_id,
        get_db_connection,
        is_postgres,
    )


def init_db():
    """Initialize required tables on PostgreSQL or SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()
    pg = is_postgres()
    id_col = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_col = "DOUBLE PRECISION" if pg else "REAL"

    cursor.execute(f'''
        CREATE TABLE IF NOT EXISTS patients (
            id {id_col},
            name TEXT,
            age INTEGER,
            gender INTEGER,
            height_cm {real_col},
            weight_kg {real_col},
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute(f'''
        CREATE TABLE IF NOT EXISTS assessments (
            id {id_col},
            patient_id INTEGER,
            assessment_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            risk_score {real_col},
            fused_risk_score {real_col},
            risk_category TEXT,
            confidence_lower {real_col},
            confidence_upper {real_col},
            modalities_used TEXT,
            raw_data TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        )
    ''')

    if not pg:
        cursor.execute("PRAGMA table_info(latest_captures)")
        lc_cols = [c[1] for c in cursor.fetchall()]
        if lc_cols and "session_id" not in lc_cols:
            cursor.execute("DROP TABLE IF EXISTS latest_captures")

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS latest_captures (
            session_id TEXT NOT NULL DEFAULT 'default',
            modality TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            source TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (session_id, modality)
        )
    ''')
    if not pg:
        try:
            cursor.execute('PRAGMA journal_mode=WAL')
        except Exception:
            pass

    conn.commit()
    conn.close()
    print("[SUCCESS] Database initialized.")


def save_assessment(patient_data: dict, result: dict):
    """Save a patient + assessment record to PostgreSQL or SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()

    age = patient_data.get('age', 0)
    gender = patient_data.get('gender', 0)
    height_cm = patient_data.get('height_cm', 0)
    weight_kg = patient_data.get('weight_kg', 0)

    if age == 0 or age is None:
        features = result.get('features_used', {})
        age = features.get('age', features.get('age_years', 0))
        gender = features.get('gender', 0)
        height_cm = features.get('height', features.get('height_cm', 0))
        weight_kg = features.get('weight', features.get('weight_kg', 0))

    patient_id = db_insert_returning_id(
        cursor,
        '''
        INSERT INTO patients (age, gender, height_cm, weight_kg)
        VALUES (?, ?, ?, ?)
        ''',
        (age, gender, height_cm, weight_kg),
    )

    risk_score = result.get('risk_score', 0)
    fused_risk_score = result.get('fused_risk_score', 0)
    risk_category = result.get('risk_category', 'Unknown')
    confidence_interval = result.get('confidence_interval', {})
    confidence_lower = confidence_interval.get('lower', 0)
    confidence_upper = confidence_interval.get('upper', 0)
    modalities_used = result.get('modalities_used', [])
    modalities_json = json.dumps(modalities_used)
    result_json = json.dumps(result)

    db_execute(
        cursor,
        '''
        INSERT INTO assessments (
            patient_id, risk_score, fused_risk_score, risk_category,
            confidence_lower, confidence_upper, modalities_used, raw_data
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''',
        (
            patient_id,
            risk_score,
            fused_risk_score,
            risk_category,
            confidence_lower,
            confidence_upper,
            modalities_json,
            result_json,
        ),
    )

    conn.commit()
    conn.close()
    print(f"[SUCCESS] Saved patient {patient_id}: age={age}, gender={gender}")
    return patient_id


def get_all_assessments(limit=100):
    """Retrieve all assessments with patient data from database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    db_execute(
        cursor,
        '''
        SELECT
            p.id as patient_id,
            p.age,
            p.gender,
            a.assessment_date as date,
            a.risk_score,
            a.fused_risk_score,
            a.risk_category,
            a.confidence_lower,
            a.confidence_upper,
            a.modalities_used
        FROM assessments a
        JOIN patients p ON a.patient_id = p.id
        ORDER BY a.assessment_date DESC
        LIMIT ?
        ''',
        (limit,),
    )

    rows = cursor.fetchall()
    conn.close()

    assessments = []
    for row in rows:
        assessments.append({
            'patient_id': row[0],
            'age': row[1],
            'gender': row[2],
            'date': str(row[3]) if row[3] is not None else '',
            'risk_score': row[4],
            'fused_risk_score': row[5],
            'risk_category': row[6],
            'confidence_lower': row[7],
            'confidence_upper': row[8],
            'modalities_used': json.loads(row[9]) if row[9] else []
        })

    return assessments


def get_assessment_by_id(assessment_id: int):
    """Retrieve complete assessment payload including raw data and patient vitals."""
    conn = get_db_connection()
    cursor = conn.cursor()
    db_execute(
        cursor,
        '''
        SELECT
            a.id, a.patient_id, a.assessment_date, a.risk_score,
            a.fused_risk_score, a.risk_category, a.confidence_lower,
            a.confidence_upper, a.modalities_used, a.raw_data,
            p.age, p.gender, p.height_cm, p.weight_kg, p.name
        FROM assessments a
        JOIN patients p ON a.patient_id = p.id
        WHERE a.id = ?
        ''',
        (assessment_id,),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    raw_res = json.loads(row[9]) if row[9] else {}
    return {
        'id': row[0],
        'patient_id': row[1],
        'date': str(row[2]) if row[2] is not None else '',
        'risk_score': row[3],
        'fused_risk_score': row[4],
        'risk_category': row[5],
        'confidence_lower': row[6],
        'confidence_upper': row[7],
        'modalities_used': json.loads(row[8]) if row[8] else [],
        'assessment_result': raw_res,
        'patient_data': {
            'id': row[1],
            'age': row[10],
            'gender': row[11],
            'height_cm': row[12],
            'weight_kg': row[13],
            'name': row[14] or f"Patient #{row[1]}"
        }
    }


def get_patient_trajectory(patient_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve chronological longitudinal trajectory for a specific patient."""
    conn = get_db_connection()
    cursor = conn.cursor()
    db_execute(
        cursor,
        '''
        SELECT
            a.id, a.assessment_date, a.risk_score, a.fused_risk_score,
            a.risk_category, a.confidence_lower, a.confidence_upper,
            a.modalities_used, a.raw_data
        FROM assessments a
        WHERE a.patient_id = ?
        ORDER BY a.assessment_date ASC
        ''',
        (patient_id,),
    )
    rows = cursor.fetchall()

    db_execute(cursor, 'SELECT id, name, age, gender, height_cm, weight_kg FROM patients WHERE id = ?', (patient_id,))
    pat_row = cursor.fetchone()
    conn.close()

    if not pat_row:
        return None

    patient_info = {
        'id': pat_row[0],
        'name': pat_row[1] or f"Patient #{pat_row[0]}",
        'age': pat_row[2],
        'gender': pat_row[3],
        'height_cm': pat_row[4],
        'weight_kg': pat_row[5]
    }

    visits = []
    for r in rows:
        raw_res = json.loads(r[8]) if r[8] else {}
        features = raw_res.get('features_used', {})
        visits.append({
            'assessment_id': r[0],
            'date': str(r[1]) if r[1] is not None else '',
            'tabular_risk': r[2],
            'fused_risk': r[3],
            'risk_category': r[4],
            'confidence_interval': {'lower': r[5], 'upper': r[6]},
            'modalities': json.loads(r[7]) if r[7] else [],
            'systolic_bp': features.get('ap_hi', 120),
            'diastolic_bp': features.get('ap_lo', 80),
            'bmi': features.get('bmi', round(pat_row[5]/((pat_row[4]/100)**2), 1) if pat_row[4] else 24.0),
            'cholesterol': features.get('cholesterol', 1),
            'glucose': features.get('gluc', 1)
        })

    return {
        'patient': patient_info,
        'total_visits': len(visits),
        'visits': visits
    }


def get_distinct_patients():
    """Retrieve distinct patients with their summary assessment stats."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT
            p.id, p.name, p.age, p.gender, p.height_cm, p.weight_kg,
            COUNT(a.id) as visit_count,
            MAX(a.assessment_date) as last_visit,
            AVG(a.fused_risk_score) as avg_risk,
            (SELECT fused_risk_score FROM assessments WHERE patient_id = p.id ORDER BY assessment_date DESC LIMIT 1) as latest_risk,
            (SELECT risk_category FROM assessments WHERE patient_id = p.id ORDER BY assessment_date DESC LIMIT 1) as latest_category
        FROM patients p
        LEFT JOIN assessments a ON p.id = a.patient_id
        GROUP BY p.id, p.name, p.age, p.gender, p.height_cm, p.weight_kg
        ORDER BY p.id DESC
    ''')
    rows = cursor.fetchall()
    conn.close()

    patients = []
    for r in rows:
        patients.append({
            'patient_id': r[0],
            'name': r[1] or f"Patient #{r[0]}",
            'age': r[2],
            'gender': r[3],
            'height_cm': r[4],
            'weight_kg': r[5],
            'visit_count': r[6],
            'last_visit': str(r[7]) if r[7] is not None else None,
            'avg_risk': round(r[8], 1) if r[8] is not None else 0.0,
            'latest_risk': round(r[9], 1) if r[9] is not None else 0.0,
            'latest_category': r[10] or 'N/A'
        })
    return patients


def get_statistics():
    """Retrieve summary statistics for assessments."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('SELECT COUNT(*) FROM assessments')
    total = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM assessments WHERE risk_category LIKE '%High%'")
    high_risk = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM assessments WHERE risk_category LIKE '%Mod%'")
    moderate_risk = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM assessments WHERE risk_category LIKE '%Low%'")
    low_risk = cursor.fetchone()[0] or 0

    conn.close()

    return {
        'total': total,
        'high_risk': high_risk,
        'moderate_risk': moderate_risk,
        'low_risk': low_risk
    }


def clear_database():
    """Clear all data from the database (for testing)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM assessments')
    cursor.execute('DELETE FROM patients')
    if not is_postgres():
        cursor.execute('DELETE FROM sqlite_sequence WHERE name IN ("assessments", "patients")')
    conn.commit()
    conn.close()
    print("[SUCCESS] Database cleared!")


def save_latest_capture(
    modality: str,
    payload: Dict[str, Any],
    source: str = "sensor",
    session_id: str = "default",
) -> str:
    """Persist latest sensor/voice capture across workers/services, scoped by session_id."""
    updated_at = datetime.now().isoformat(timespec="seconds")
    sid = str(session_id or "default").strip() or "default"
    conn = get_db_connection(timeout=5.0)
    try:
        cursor = conn.cursor()
        db_execute(
            cursor,
            '''
            INSERT INTO latest_captures (session_id, modality, payload_json, source, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id, modality) DO UPDATE SET
                payload_json = excluded.payload_json,
                source = excluded.source,
                updated_at = excluded.updated_at
            ''',
            (sid, str(modality).lower().strip(), json.dumps(payload), source, updated_at),
        )
        conn.commit()
    finally:
        conn.close()
    return updated_at


def get_latest_captures(
    modality: Optional[str] = None,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Retrieve latest synced mobile/desktop capture(s) for a specific session_id."""
    if not is_postgres() and not os.path.exists(DB_PATH):
        return {}
    sid = str(session_id or "default").strip() or "default"
    conn = get_db_connection(timeout=5.0)
    try:
        cursor = conn.cursor()
        if modality:
            db_execute(
                cursor,
                "SELECT modality, payload_json, source, updated_at FROM latest_captures WHERE session_id = ? AND modality = ?",
                (sid, str(modality).lower().strip()),
            )
        else:
            db_execute(
                cursor,
                "SELECT modality, payload_json, source, updated_at FROM latest_captures WHERE session_id = ?",
                (sid,),
            )
        rows = cursor.fetchall()
    except Exception:
        return {}
    finally:
        conn.close()

    out: Dict[str, Any] = {}
    for mod, p_json, src, ts in rows:
        try:
            payload = json.loads(p_json)
        except Exception:
            payload = {}
        out[mod] = {"modality": mod, "session_id": sid, "source": src, "updated_at": ts, "data": payload}
    return out.get(str(modality).lower().strip(), {}) if modality else out


def clear_latest_captures(
    modality: Optional[str] = None,
    session_id: str = "default",
) -> None:
    """Clear stored latest captures (all or a specific modality) for a session_id."""
    if not is_postgres() and not os.path.exists(DB_PATH):
        return
    sid = str(session_id or "default").strip() or "default"
    conn = get_db_connection(timeout=5.0)
    try:
        cursor = conn.cursor()
        if modality:
            db_execute(
                cursor,
                "DELETE FROM latest_captures WHERE session_id = ? AND modality = ?",
                (sid, str(modality).lower().strip()),
            )
        else:
            db_execute(cursor, "DELETE FROM latest_captures WHERE session_id = ?", (sid,))
        conn.commit()
    except Exception:
        pass
    finally:
        conn.close()


def recalibrate_risk_categories() -> int:
    """Recalculate clinical risk tier labels across all persisted assessments."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE assessments
        SET risk_category = CASE
            WHEN fused_risk_score < 30.0 THEN 'Low Risk'
            WHEN fused_risk_score < 60.0 THEN 'Moderate Risk'
            ELSE 'High Risk'
        END
    ''')
    updated = cursor.rowcount
    conn.commit()
    conn.close()
    return int(updated or 0)


def add_followup_assessment(patient_id: int, result: Dict[str, Any]) -> int:
    """Insert a follow-up visit assessment for an existing patient_id."""
    init_db()
    ci = result.get('confidence_interval')
    ci_dict = ci if isinstance(ci, dict) else {}
    conn = get_db_connection()
    cursor = conn.cursor()
    db_execute(cursor, "SELECT 1 FROM patients WHERE id = ?", (int(patient_id),))
    if not cursor.fetchone():
        conn.close()
        raise ValueError(f"Patient {patient_id} not found")
    assessment_id = db_insert_returning_id(
        cursor,
        '''
        INSERT INTO assessments (
            patient_id, risk_score, fused_risk_score, risk_category,
            confidence_lower, confidence_upper, modalities_used, raw_data
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''',
        (
            int(patient_id),
            float(result.get('risk_score', 50.0)),
            float(result.get('fused_risk_score', 50.0)),
            str(result.get('risk_category', 'Moderate Risk')),
            float(ci_dict.get('lower', 40.0)),
            float(ci_dict.get('upper', 60.0)),
            json.dumps(result.get('modalities_used', ['tabular'])),
            json.dumps(result),
        ),
    )
    conn.commit()
    conn.close()
    return assessment_id


if __name__ == "__main__":
    init_db()
    stats = get_statistics()
    print(f"Total assessments: {stats['total']}")
    print(f"High risk: {stats['high_risk']}")
    print(f"Moderate risk: {stats['moderate_risk']}")
    print(f"Low risk: {stats['low_risk']}")
