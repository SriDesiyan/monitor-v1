# restaurant_monitoring/runtime/business/database/db.py
"""
Database Connection and Session setup.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from runtime.config_loader import CONFIG

from pathlib import Path

db_path = CONFIG.get("database", {}).get("analytics_db", "restaurant_analytics.db")
Path(db_path).parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{db_path}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
