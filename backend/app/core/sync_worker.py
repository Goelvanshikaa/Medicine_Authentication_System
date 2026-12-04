import asyncio
import json
import logging

# pyrefly: ignore [missing-import]
from sqlalchemy import create_engine, text
# pyrefly: ignore [missing-import]
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.database.session import SessionLocal, get_postgres_engine
from app.database.models import Scan

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# This event is set by the API when a new scan arrives
sync_event = asyncio.Event()
sync_loop = None


def request_sync():
    """Wake the sync loop safely when called from a request worker thread."""
    if sync_loop is not None and sync_loop.is_running():
        sync_loop.call_soon_threadsafe(sync_event.set)
    else:
        sync_event.set()


def get_sync_wait_seconds(failure_count: int = 0) -> int:
    """Return a bounded retry delay after sync failures.

    - immediate sync when a scan arrives or after a successful sync
    - exponential backoff on failed attempts, capped to a reasonable ceiling
    """
    if failure_count <= 0:
        return settings.sync_interval_seconds
    backoff = settings.sync_retry_backoff_seconds * (2 ** (failure_count - 1))
    return min(backoff, settings.sync_retry_max_seconds)


def sync_batch():
    """Synchronizes a batch of pending local records to PostgreSQL."""
    local_db = SessionLocal()
    pg_engine = None

    try:
        pg_engine = get_postgres_engine()
        if not pg_engine:
            logger.warning("POSTGRES_URL is not configured; cloud sync skipped.")
            return False

        # Get pending records (bounded batch)
        pending_scans = local_db.query(Scan).filter(Scan.sync_status == "pending").limit(100).all()
        if not pending_scans:
            return False

        logger.info(f"Attempting to sync {len(pending_scans)} scans.")

        channel_columns = [f"channel_{index}" for index in range(1, 15)]
        channel_sql = ", ".join(channel_columns)
        channel_parameters = ", ".join(f":{column}" for column in channel_columns)
        insert_query = text(f"""
            INSERT INTO scans
            (device_id, scan_id, batch_id, medicine_name, timestamp, {channel_sql},
             classification, confidence_score, anomaly_score, classification_status, anomaly_status, final_status,
             number_of_readings, stability_cv, ml_result, sync_status)
            VALUES
            (:device_id, :scan_id, :batch_id, :medicine_name, :timestamp, {channel_parameters},
             :classification, :confidence_score, :anomaly_score, :classification_status, :anomaly_status, :final_status,
             :number_of_readings, :stability_cv, CAST(:ml_result AS JSONB), :sync_status)
            ON CONFLICT (device_id, scan_id) DO UPDATE
            SET sync_status = EXCLUDED.sync_status
        """)

        params = []
        for scan in pending_scans:
            params.append({
                "device_id": scan.device_id,
                "scan_id": scan.scan_id,
                "batch_id": scan.batch_id,
                "medicine_name": scan.medicine_name,
                "timestamp": scan.timestamp,
                **{
                    column: getattr(scan, column)
                    for column in channel_columns
                },
                "classification": scan.classification,
                "confidence_score": scan.confidence_score,
                "anomaly_score": scan.anomaly_score,
                "classification_status": scan.classification_status,
                "anomaly_status": scan.anomaly_status,
                "final_status": scan.final_status,
                "number_of_readings": scan.number_of_readings,
                "stability_cv": scan.stability_cv,
                "ml_result": json.dumps(scan.ml_result) if scan.ml_result is not None else None,
                "sync_status": "synced",
            })

        with pg_engine.begin() as pg_conn:
            pg_conn.execute(insert_query, params)

        # Mark local as synced only after successful upload
        for scan in pending_scans:
            scan.sync_status = "synced"

        local_db.commit()
        logger.info(f"Successfully synced {len(pending_scans)} scans.")
        return True

    except Exception as e:
        logger.error(f"Error during synchronization: {e}")
        local_db.rollback()
        return False
    finally:
        local_db.close()
        if pg_engine is not None:
            pg_engine.dispose()


async def persistent_sync_loop():
    """Runs forever, triggering on an event or periodic timeout."""
    global sync_loop
    sync_loop = asyncio.get_running_loop()
    logger.info("Starting persistent synchronization loop...")
    failure_count = 0

    while True:
        synced_any = await asyncio.to_thread(sync_batch)
        if synced_any:
            failure_count = 0
            continue

        failure_count += 1

        wait_seconds = get_sync_wait_seconds(failure_count)
        try:
            await asyncio.wait_for(sync_event.wait(), timeout=wait_seconds)
            sync_event.clear()
        except asyncio.TimeoutError:
            pass
