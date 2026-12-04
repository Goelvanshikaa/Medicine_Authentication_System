
from datetime import date, datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# BATCH SCHEMAS
# ============================================================

class BatchBase(BaseModel):
    batch_id: str
    medicine_name: Optional[str] = None
    manufacturer: Optional[str] = None
    batch_number: Optional[str] = None
    manufacturing_date: Optional[date] = None
    expiry_date: Optional[date] = None


class BatchCreate(BatchBase):
    pass


class BatchResponse(BatchBase):
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================
# ML EXPLAINABILITY SCHEMAS
# ============================================================

class MLTopChannel(BaseModel):
    channel: str
    shap_value: float
    contribution: str
    importance: float


class MLClassificationExplanation(BaseModel):
    method: Optional[str] = None
    explains: Optional[str] = None
    predicted_medicine: Optional[str] = None
    status: Optional[str] = None
    reason: Optional[str] = None

    top_channels: List[MLTopChannel] = Field(
        default_factory=list
    )


class MLAnomalyExplanation(BaseModel):
    method: Optional[str] = None
    explains: Optional[str] = None
    status: Optional[str] = None

    # Additional anomaly explanation metadata
    anomaly_percentage_type: Optional[str] = None
    interpretation: Optional[str] = None


class MLExplainability(BaseModel):
    summary: Optional[str] = None

    narrative: List[str] = Field(
        default_factory=list
    )

    classification: Optional[MLClassificationExplanation] = None
    anomaly: Optional[MLAnomalyExplanation] = None


# ============================================================
# SCAN DATA
# ============================================================

class MLScanData(BaseModel):
    n_readings: Optional[int] = Field(
        default=None,
        ge=1,
    )

    aggregated_reading: Dict[str, float] = Field(
        default_factory=dict
    )

    channel_std: Dict[str, float] = Field(
        default_factory=dict
    )

    stability_cv: Optional[float] = Field(
        default=None,
        ge=0.0,
    )


# ============================================================
# SCAN ANALYSIS REQUEST
# ============================================================

class ScanAnalysisRequest(BaseModel):
    """
    The frontend sends one channel-wise median reading.

    Example:
    {
        "reading": {
            "F2_425": 120.0,
            "FZ_450": 150.0
        },
        "n_readings": 100
    }
    """

    reading: Dict[str, float]

    n_readings: int = Field(
        default=100,
        ge=1,
    )


# ============================================================
# SCAN BASE SCHEMA
# ============================================================

class ScanBase(BaseModel):
    scan_id: Optional[int] = None
    batch_id: Optional[str] = None
    medicine_name: Optional[str] = None

    # Existing database channel columns
    channel_1: Optional[float] = None
    channel_2: Optional[float] = None
    channel_3: Optional[float] = None
    channel_4: Optional[float] = None
    channel_5: Optional[float] = None
    channel_6: Optional[float] = None
    channel_7: Optional[float] = None
    channel_8: Optional[float] = None
    channel_9: Optional[float] = None
    channel_10: Optional[float] = None
    channel_11: Optional[float] = None
    channel_12: Optional[float] = None
    channel_13: Optional[float] = None
    channel_14: Optional[float] = None

    classification: Optional[str] = None

    confidence_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    anomaly_score: Optional[float] = Field(
        default=None,
        ge=0.0,
    )


# ============================================================
# SCAN CREATE SCHEMA
# ============================================================

class ScanCreate(ScanBase):
    medicine: Optional[str] = None

    classification_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    # Classification and authentication statuses
    classification_status: Optional[str] = None
    anomaly_status: Optional[str] = None
    final_status: Optional[str] = None

    classification_accepted: Optional[bool] = None

    # NEW: normalized anomaly index (0-100)
    anomaly_percentage: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
    )

    # Anomaly calibration boundaries
    genuine_threshold: Optional[float] = None
    counterfeit_threshold: Optional[float] = None

    # Explainability and acquisition information
    explainability: Optional[MLExplainability] = None
    scan_data: Optional[MLScanData] = None

    classification_probabilities: Dict[str, float] = Field(
        default_factory=dict
    )


# ============================================================
# SCAN RESPONSE SCHEMA
# ============================================================

class ScanResponse(ScanBase):
    id: int
    scan_id: int

    device_id: str
    timestamp: datetime
    sync_status: str

    medicine: Optional[str] = None

    classification_confidence: Optional[float] = None
    classification_status: Optional[str] = None
    anomaly_status: Optional[str] = None
    final_status: Optional[str] = None

    number_of_readings: Optional[int] = None
    stability_cv: Optional[float] = None

    # Complete ML response, including anomaly_percentage
    ml_result: Optional[dict] = None

    model_config = ConfigDict(
        from_attributes=True
    )
