# pyrefly: ignore [missing-import]
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Date, JSON
# pyrefly: ignore [missing-import]
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database.session import Base

class Batch(Base):
    __tablename__ = "batches"

    batch_id = Column(String, primary_key=True, index=True)
    medicine_name = Column(String, nullable=True)
    manufacturer = Column(String, nullable=True)
    batch_number = Column(String, nullable=True)
    manufacturing_date = Column(Date, nullable=True)
    expiry_date = Column(Date, nullable=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    scans = relationship("Scan", back_populates="batch")

class Scan(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    scan_id = Column(Integer, unique=True, nullable=True, index=True)
    device_id = Column(String, nullable=False)
    batch_id = Column(String, ForeignKey("batches.batch_id"), nullable=True)
    medicine_name = Column(String, nullable=True)
    timestamp = Column(DateTime, nullable=False, index=True, default=lambda: datetime.now(timezone.utc))
    channel_1 = Column(Float, nullable=True)
    channel_2 = Column(Float, nullable=True)
    channel_3 = Column(Float, nullable=True)
    channel_4 = Column(Float, nullable=True)
    channel_5 = Column(Float, nullable=True)
    channel_6 = Column(Float, nullable=True)
    channel_7 = Column(Float, nullable=True)
    channel_8 = Column(Float, nullable=True)
    channel_9 = Column(Float, nullable=True)
    channel_10 = Column(Float, nullable=True)
    channel_11 = Column(Float, nullable=True)
    channel_12 = Column(Float, nullable=True)
    channel_13 = Column(Float, nullable=True)
    channel_14 = Column(Float, nullable=True)
    classification = Column(String, nullable=True)
    confidence_score = Column(Float, nullable=True)
    anomaly_score = Column(Float, nullable=True)
    classification_status = Column(String, nullable=True)
    anomaly_status = Column(String, nullable=True)
    final_status = Column(String, nullable=True)
    number_of_readings = Column(Integer, nullable=True)
    stability_cv = Column(Float, nullable=True)
    ml_result = Column(JSON, nullable=True)
    sync_status = Column(String, nullable=False, index=True, default="pending")

    batch = relationship("Batch", back_populates="scans")
