
from datetime import datetime, timezone
from pathlib import Path
import sys

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.database.models import Scan

from app.schemas.schemas import (
    ScanAnalysisRequest,
    ScanCreate,
    ScanResponse,
)

from app.core.config import settings


router = APIRouter()


# ============================================================
# AS7343 CHANNEL TO DATABASE COLUMN MAPPING
# ============================================================

AS7343_DATABASE_MAPPING = {
    "F2_425": "channel_1",
    "FZ_450": "channel_2",
    "F3_475": "channel_3",
    "F4_515": "channel_4",
    "F5_550": "channel_5",
    "FY_555": "channel_6",
    "FXL_600": "channel_7",
    "F6_640": "channel_8",
    "F7_690": "channel_9",
    "NIR_855": "channel_10",
    "VIS": "channel_11",
}


# ============================================================
# ML INFERENCE
# ============================================================

def run_ml_inference(reading):
    """
    Import and run inference using exactly one aggregated
    AS7343 reading.
    """

    project_root = Path(__file__).resolve().parents[3]

    ml_src = project_root / "ml" / "src"

    if not ml_src.exists():
        raise FileNotFoundError(
            f"ML source directory not found: {ml_src}"
        )

    if str(ml_src) not in sys.path:
        sys.path.insert(0, str(ml_src))

    from ml_inference import authenticate_scan

    return authenticate_scan(reading)


# ============================================================
# SAVE SCAN TO LOCAL DATABASE
# ============================================================

def create_scan(scan: ScanCreate, db: Session):
    """
    Save the scan and complete ML response.

    The existing ml_result JSON column stores:
        - Medicine classification
        - Classification probabilities
        - Classification confidence
        - Anomaly score
        - Anomaly percentage
        - Genuine and upper anomaly thresholds
        - SHAP explanation
        - Anomaly explanation
        - Aggregated sensor reading
        - Scan acquisition information

    No new database column is required.
    """

    raw_payload = scan.model_dump(
        mode="json",
        exclude_none=True,
    )

    scan_data = raw_payload.get(
        "scan_data",
        {},
    )

    aggregated = scan_data.get(
        "aggregated_reading",
        {},
    )

    # --------------------------------------------------------
    # Existing Scan model fields
    # --------------------------------------------------------

    allowed_base_fields = {
        "scan_id",
        "batch_id",
        "medicine_name",
        "channel_1",
        "channel_2",
        "channel_3",
        "channel_4",
        "channel_5",
        "channel_6",
        "channel_7",
        "channel_8",
        "channel_9",
        "channel_10",
        "channel_11",
        "channel_12",
        "channel_13",
        "channel_14",
        "classification",
        "confidence_score",
        "anomaly_score",
    }

    payload = {}

    for key in allowed_base_fields:
        if raw_payload.get(key) is not None:
            payload[key] = raw_payload[key]

    # --------------------------------------------------------
    # Map AS7343 sensor channels to database columns
    # --------------------------------------------------------

    for sensor_channel, database_column in (
        AS7343_DATABASE_MAPPING.items()
    ):

        value = aggregated.get(sensor_channel)

        if value is not None:
            payload[database_column] = float(value)

    # --------------------------------------------------------
    # Medicine information
    # --------------------------------------------------------

    payload["medicine_name"] = raw_payload.get(
        "medicine"
    )

    # --------------------------------------------------------
    # Classification information
    # --------------------------------------------------------

    payload["confidence_score"] = raw_payload.get(
        "classification_confidence"
    )

    payload["classification_status"] = raw_payload.get(
        "classification_status"
    )

    # --------------------------------------------------------
    # Anomaly information
    # --------------------------------------------------------

    payload["anomaly_status"] = raw_payload.get(
        "anomaly_status"
    )

    payload["anomaly_score"] = raw_payload.get(
        "anomaly_score"
    )

    # IMPORTANT:
    # anomaly_percentage is stored inside ml_result.
    # It does not require a separate database column.

    # --------------------------------------------------------
    # Final authentication status
    # --------------------------------------------------------

    payload["final_status"] = raw_payload.get(
        "final_status"
    )

    # --------------------------------------------------------
    # Scan acquisition information
    # --------------------------------------------------------

    payload["number_of_readings"] = scan_data.get(
        "n_readings"
    )

    payload["stability_cv"] = scan_data.get(
        "stability_cv"
    )

    # --------------------------------------------------------
    # Broad classification label
    # --------------------------------------------------------

    final_status = raw_payload.get(
        "final_status"
    )

    if final_status == "GENUINE":

        payload["classification"] = "Genuine"

    elif final_status == "COUNTERFEIT":

        payload["classification"] = "Counterfeit"

    elif final_status == "SUSPICIOUS":

        payload["classification"] = "Suspicious"

    else:

        # Do not label uncertain or insufficient-reference
        # results as genuine or counterfeit.
        payload["classification"] = None

    # --------------------------------------------------------
    # Store the complete ML response
    # --------------------------------------------------------

    # ScanCreate now explicitly supports anomaly_percentage,
    # genuine_threshold and counterfeit_threshold.
    #
    # Therefore these fields survive model_dump() and are
    # retained in this JSON column.

    payload["ml_result"] = raw_payload

    # --------------------------------------------------------
    # Create database record
    # --------------------------------------------------------

    new_scan = Scan(
        **payload,
        device_id=settings.device_id,
        sync_status="pending",
        timestamp=datetime.now(timezone.utc),
    )

    try:

        db.add(new_scan)

        db.commit()

        db.refresh(new_scan)

        if new_scan.scan_id is None:
            new_scan.scan_id = new_scan.id

        db.commit()

        db.refresh(new_scan)

    except Exception:

        db.rollback()

        raise

    return new_scan


# ============================================================
# ANALYZE SCAN
# ============================================================

@router.post(
    "/analyze",
    status_code=201,
)
def analyze_scan(
    payload: ScanAnalysisRequest,
    db: Session = Depends(get_db),
):
    """
    Frontend request:

    {
        "reading": {
            "F2_425": 120.0,
            "FZ_450": 150.0,
            "F3_475": 180.0
        },
        "n_readings": 100
    }

    The frontend has already aggregated the 100 measurements.

    Only one aggregated reading is passed to ML inference.
    """

    # --------------------------------------------------------
    # 1. Run ML inference
    # --------------------------------------------------------

    try:

        ml_result = run_ml_inference(
            payload.reading
        )

    except (ImportError, ModuleNotFoundError) as error:

        raise HTTPException(
            status_code=503,
            detail=(
                f"ML dependencies are unavailable: {error}"
            ),
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=(
                f"ML model or training files are unavailable: {error}"
            ),
        ) from error

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"ML inference failed: {error}",
        ) from error

    # --------------------------------------------------------
    # 2. Attach scan acquisition information
    # --------------------------------------------------------

    ml_result["scan_data"] = {
        "n_readings": payload.n_readings,
        "aggregated_reading": payload.reading,
    }

    # --------------------------------------------------------
    # 3. Validate and save complete ML result
    # --------------------------------------------------------

    try:

        scan = ScanCreate.model_validate(
            ml_result
        )

        saved_scan = create_scan(
            scan,
            db,
        )

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Unable to save scan: {error}",
        ) from error

    # --------------------------------------------------------
    # 4. Return result to frontend
    # --------------------------------------------------------

    # Return the original ML result so the frontend receives
    # anomaly_percentage directly under result.

    return {
        "result": ml_result,
        "scan": saved_scan,
    }


# ============================================================
# CREATE SCAN MANUALLY
# ============================================================

@router.post(
    "/",
    response_model=ScanResponse,
    status_code=201,
)
def create_scan_record(
    scan: ScanCreate,
    db: Session = Depends(get_db),
):
    """
    Optional endpoint for creating a scan record directly.
    """

    try:

        saved_scan = create_scan(
            scan,
            db,
        )

        return saved_scan

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Unable to save scan: {error}",
        ) from error


# ============================================================
# GET RECENT SCANS
# ============================================================

@router.get(
    "/",
    response_model=list[ScanResponse],
)
def get_scans(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    return (
        db.query(Scan)
        .order_by(Scan.timestamp.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


# ============================================================
# GET ONE SCAN
# ============================================================

@router.get(
    "/{scan_id}",
    response_model=ScanResponse,
)
def get_scan(
    scan_id: int,
    db: Session = Depends(get_db),
):
    scan = (
        db.query(Scan)
        .filter(Scan.scan_id == scan_id)
        .first()
    )

    if scan is None:

        raise HTTPException(
            status_code=404,
            detail="Scan not found.",
        )

    return scan
