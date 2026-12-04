
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

import {
  captureArduinoReadings,
  aggregateReadings,
} from "./arduinoSerial";


// ============================================================
// CONFIGURATION
// ============================================================

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

const ANALYZE_ENDPOINT = "/api/scans/analyze";
const RESULT_ENDPOINT = "/api/scans";
const REQUIRED_READINGS = 100;


// ============================================================
// HELPERS
// ============================================================

function formatTimestamp(value) {
  if (!value) return "Just now";

  return new Date(value).toLocaleString([], {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}


function formatNumber(value, digits = 3) {
  if (value == null || !Number.isFinite(Number(value))) {
    return "N/A";
  }

  return Number(value).toFixed(digits);
}


// ============================================================
// NORMALIZE BACKEND RESPONSE
// ============================================================

function normalizeResult(data) {
  const scan = data.scan || data;

  // New scan:
  //   data.result contains the ML response.
  //
  // Previously saved scan:
  //   data.ml_result contains the ML response.

  const model =
    data.result ||
    data.ml_result ||
    scan.ml_result ||
    data;

  const rawStatus = String(
    model.final_status ||
    scan.final_status ||
    "SUSPICIOUS"
  ).toUpperCase();

  let verdict = "suspicious";

  if (rawStatus === "GENUINE") {
    verdict = "genuine";
  } else if (rawStatus === "COUNTERFEIT") {
    verdict = "counterfeit";
  }

  const scanData = model.scan_data || {};

  const explainability = model.explainability || {};

  const classificationExplanation =
    explainability.classification || {};

  return {
    verdict,

    finalStatus: rawStatus,

    scanId: scan.scan_id,

    medicine:
      model.medicine ||
      model.medicine_name ||
      scan.medicine_name ||
      "Unknown",

    confidence:
      model.classification_confidence ??
      scan.confidence_score ??
      null,

    // Original squared Mahalanobis distance.
    anomalyScore:
      model.anomaly_score ??
      scan.anomaly_score ??
      null,

    // NEW: normalized 0-100 anomaly index.
    anomalyPercentage:
      model.anomaly_percentage ??
      scan.ml_result?.anomaly_percentage ??
      null,

    genuineThreshold:
      model.genuine_threshold ??
      scan.ml_result?.genuine_threshold ??
      null,

    counterfeitThreshold:
      model.counterfeit_threshold ??
      scan.ml_result?.counterfeit_threshold ??
      null,

    classificationStatus:
      model.classification_status ||
      scan.classification_status ||
      "N/A",

    anomalyStatus:
      model.anomaly_status ||
      scan.anomaly_status ||
      "N/A",

    probabilities:
      model.classification_probabilities || {},

    scanData,

    explainability,

    topChannels:
      classificationExplanation.top_channels || [],

    shapStatus:
      classificationExplanation.status || "UNAVAILABLE",

    explanationSummary:
      explainability.summary || "",

    explanationNarrative:
      explainability.narrative || [],

    timestamp: scan.timestamp,

    scan,

    raw: data,
  };
}


// ============================================================
// METRIC COMPONENT
// ============================================================

function Metric({ label, value, percent }) {
  const safePercent = Math.max(
    0,
    Math.min(100, Number(percent) || 0)
  );

  return (
    <div className="metric">
      <span>{label}</span>

      <strong>
        {value} <small>/ 100</small>
      </strong>

      <i>
        <em style={{ width: `${safePercent}%` }} />
      </i>
    </div>
  );
}


// ============================================================
// SPECTRAL CHANNEL COMPONENT
// ============================================================

function SpectralChannels({ reading }) {
  const entries = Object.entries(reading || {});

  if (!entries.length) {
    return <p>No aggregated spectral readings available.</p>;
  }

  const values = entries.map(([, value]) => Number(value));

  const maxValue = Math.max(...values, 1);

  return (
    <div className="spectral-channel-list">
      {entries.map(([channel, value]) => {
        const numericValue = Number(value);

        const percentage = Math.max(
          0,
          Math.min(100, (numericValue / maxValue) * 100)
        );

        return (
          <div className="feature" key={channel}>
            <span>{channel}</span>

            <i>
              <em style={{ width: `${percentage}%` }} />
            </i>

            <b>{formatNumber(numericValue, 1)}</b>
          </div>
        );
      })}
    </div>
  );
}


// ============================================================
// SHAP EXPLANATION COMPONENT
// ============================================================

function ShapExplanation({
  channels,
  status,
  summary,
}) {
  if (status !== "AVAILABLE" || !channels.length) {
    return (
      <div className="shap-unavailable">
        <p>
          SHAP explanation is currently unavailable for this scan.
        </p>

        <small>
          The authentication result is still available. No
          artificial feature contributions are displayed.
        </small>
      </div>
    );
  }

  const maxImportance = Math.max(
    ...channels.map((item) => Number(item.importance || 0)),
    0.000001
  );

  return (
    <div>
      {summary && <p className="shap-summary">{summary}</p>}

      {channels.map((item) => {
        const importance = Number(item.importance || 0);
        const shapValue = Number(item.shap_value || 0);

        const percentage = Math.max(
          0,
          Math.min(100, (importance / maxImportance) * 100)
        );

        const contribution = item.contribution || "neutral";

        return (
          <div className="feature" key={item.channel}>
            <span>{item.channel}</span>

            <i>
              <em
                className={contribution}
                style={{ width: `${percentage}%` }}
              />
            </i>

            <b
              className={
                contribution === "positive"
                  ? "shap-positive"
                  : contribution === "negative"
                  ? "shap-negative"
                  : ""
              }
            >
              {shapValue > 0 ? "+" : ""}
              {formatNumber(shapValue, 4)}
            </b>
          </div>
        );
      })}

      <small className="shap-legend">
        Positive values increase the predicted medicine probability.
        Negative values decrease it. Values are SHAP contributions
        to the classifier probability.
      </small>
    </div>
  );
}


// ============================================================
// MAIN APPLICATION
// ============================================================

function App() {
  const [screen, setScreen] = useState("scan");

  const [status, setStatus] = useState("ready");

  const [result, setResult] = useState(null);

  const [recentScans, setRecentScans] = useState([]);

  const [error, setError] = useState("");

  const [backendOnline, setBackendOnline] = useState(false);

  const [scanProgress, setScanProgress] = useState(0);


  // ----------------------------------------------------------
  // INITIALIZATION
  // ----------------------------------------------------------

  useEffect(() => {
    checkHealth();
    loadRecentScans();
  }, []);


  // ----------------------------------------------------------
  // CHECK BACKEND CONNECTION
  // ----------------------------------------------------------

  async function checkHealth() {
    try {
      const response = await fetch(`${API_BASE}/health`);
      setBackendOnline(response.ok);
    } catch {
      setBackendOnline(false);
    }
  }


  // ----------------------------------------------------------
  // LOAD RECENT SCANS
  // ----------------------------------------------------------

  async function loadRecentScans() {
    try {
      const response = await fetch(
        `${API_BASE}${RESULT_ENDPOINT}/?limit=4`
      );

      if (response.ok) {
        const scans = await response.json();
        setRecentScans(scans);
      }
    } catch {
      setRecentScans([]);
    }
  }


  // ----------------------------------------------------------
  // START SCAN
  // ----------------------------------------------------------

  async function startScan() {
    if (status === "scanning" || status === "processing") {
      return;
    }

    setError("");
    setResult(null);
    setScanProgress(0);
    setStatus("scanning");

    try {
      // STEP 1: Capture 100 Arduino readings over USB.

      const readings = await captureArduinoReadings(
        ({ completed, total }) => {
          setScanProgress(
            Math.round((completed / total) * 100)
          );
        }
      );

      // STEP 2: Verify the number of readings.

      if (readings.length !== REQUIRED_READINGS) {
        throw new Error(
          `Expected ${REQUIRED_READINGS} readings, received ${readings.length}.`
        );
      }

      setScanProgress(100);
      setStatus("processing");

      // STEP 3: Calculate the channel-wise median.

      const aggregatedReading = aggregateReadings(readings);

      console.log("Individual Arduino readings:", readings);

      console.log(
        "Aggregated AS7343 reading:",
        aggregatedReading
      );

      // STEP 4: Send ONE aggregated reading to FastAPI.

      const response = await fetch(
        `${API_BASE}${ANALYZE_ENDPOINT}`,
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify({
            reading: aggregatedReading,
            n_readings: readings.length,
          }),
        }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          data.detail ||
          `Backend returned HTTP ${response.status}`
        );
      }

      // STEP 5: Normalize the ML and database response.

      const normalized = normalizeResult(data);

      // STEP 6: Display the authentication result.

      setResult(normalized);

      // STEP 7: Update recent scans.

      if (normalized.scan) {
        setRecentScans((scans) => [
          normalized.scan,
          ...scans.filter(
            (scan) =>
              scan.scan_id !== normalized.scan?.scan_id
          ),
        ].slice(0, 4));
      }

      setStatus("complete");
      setScreen("result");

      loadRecentScans();

    } catch (err) {
      console.error("Scan failed:", err);

      setStatus("error");

      setError(
        err.message ||
        "Unable to complete the medicine authentication scan."
      );
    }
  }


  // ----------------------------------------------------------
  // FETCH SAVED RESULT
  // ----------------------------------------------------------

  async function fetchResult() {
    try {
      if (!result?.scanId) {
        throw new Error("No saved scan is available to refresh.");
      }

      const response = await fetch(
        `${API_BASE}${RESULT_ENDPOINT}/${result.scanId}`
      );

      if (!response.ok) {
        throw new Error(
          `Backend returned HTTP ${response.status}`
        );
      }

      const data = await response.json();

      setResult(normalizeResult(data));
      setError("");

    } catch (err) {
      setError(
        err.message ||
        "Unable to fetch the authentication result."
      );
    }
  }


  // ----------------------------------------------------------
  // OPEN A RECENT SCAN
  // ----------------------------------------------------------

  function openRecentScan(scan) {
    setResult(normalizeResult(scan));
    setError("");
    setScreen("result");
  }


  // ----------------------------------------------------------
  // START A NEW SCAN
  // ----------------------------------------------------------

  function newScan() {
    setResult(null);
    setError("");
    setStatus("ready");
    setScanProgress(0);
    setScreen("scan");
  }


  // ----------------------------------------------------------
  // RESULT METRICS
  // ----------------------------------------------------------

  const confidence =
    result?.confidence == null
      ? 0
      : Math.max(
          0,
          Math.min(
            100,
            Math.round(Number(result.confidence) * 100)
          )
        );

  // IMPORTANT:
  // The anomaly index is already normalized to 0-100.
  // Do not calculate this percentage from anomalyScore.
  const anomaly =
    result?.anomalyPercentage == null
      ? 0
      : Math.max(
          0,
          Math.min(
            100,
            Number(result.anomalyPercentage)
          )
        );

  const aggregatedReading =
    result?.scanData?.aggregated_reading || {};


  // ==========================================================
  // UI
  // ==========================================================

  return (
    <main className="app-shell">

      {/* ================================================== */}
      {/* HEADER */}
      {/* ================================================== */}

      <header className="topbar">
        <div className="brand-lockup">
          <span className="brand-mark">✦</span>

          <div>
            <div className="brand">MedGuard</div>

            <div className="subtitle">
              MEDICINE AUTHENTICATION
            </div>
          </div>
        </div>

        <div className="device-pill">
          Device: PI_001

          <span className={backendOnline ? "online" : "offline"}>
            ● {backendOnline ? "Online" : "Offline"}
          </span>
        </div>
      </header>


      {/* ================================================== */}
      {/* SCAN SCREEN */}
      {/* ================================================== */}

      {screen === "scan" && (
        <section className="scan-view">

          <div className="scan-intro">
            <h1>
              {status === "scanning"
                ? "Scanning medicine"
                : status === "processing"
                ? "Authenticating medicine"
                : "Ready to Scan"}
            </h1>

            <p>
              Place the medicine in the scanner
              <br />
              compartment and start scanning.
            </p>
          </div>


          {/* SCAN BUTTON */}

          <div
            className={`scan-orbit ${
              status === "scanning" || status === "processing"
                ? "active"
                : ""
            }`}
          >
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />

            <button
              className="scan-trigger"
              onClick={startScan}
              disabled={
                status === "scanning" ||
                status === "processing"
              }
            >
              <span className="scan-icon">⌁</span>

              <strong>
                {status === "scanning"
                  ? "SCANNING"
                  : status === "processing"
                  ? "PROCESSING"
                  : "START SCAN"}
              </strong>
            </button>
          </div>


          {/* SCAN PROGRESS */}

          {(status === "scanning" ||
            status === "processing") && (
            <div className="processing">
              <span />

              {status === "scanning"
                ? `Capturing spectral readings: ${scanProgress}/100`
                : "Processing authentication result..."}
            </div>
          )}


          {/* PROGRESS BAR */}

          {status === "scanning" && (
            <div
              style={{
                width: "min(320px, 85%)",
                margin: "12px auto",
                height: "7px",
                background: "#e5e7eb",
                borderRadius: "10px",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${scanProgress}%`,
                  height: "100%",
                  background: "#16a34a",
                  transition: "width 0.2s ease",
                }}
              />
            </div>
          )}


          {/* ERROR */}

          {error && (
            <div className="error">
              {error}
            </div>
          )}


          {/* SCAN FACTS */}

          <div className="scan-facts">
            <div>
              <b>∿</b>
              <strong>100 Readings</strong>
              <span>Per Scan</span>
            </div>

            <div>
              <b>◷</b>
              <strong>~5 sec</strong>
              <span>Scan Time</span>
            </div>

            <div>
              <b>♢</b>
              <strong>AI + Spectral</strong>
              <span>Analysis</span>
            </div>
          </div>


          {/* HOW IT WORKS */}

          <div className="how-it-works">
            <h2>⌁ &nbsp;How it works</h2>

            <div className="steps">
              <div>
                <b>1</b>
                <strong>Place Medicine</strong>
                <span>
                  Place the medicine in the scanner compartment.
                </span>
              </div>

              <div>
                <b>2</b>
                <strong>Start Scan</strong>
                <span>
                  Arduino captures 100 spectral readings.
                </span>
              </div>

              <div>
                <b>3</b>
                <strong>Get Result</strong>
                <span>
                  View the medicine authentication result.
                </span>
              </div>
            </div>
          </div>

        </section>
      )}


      {/* ================================================== */}
      {/* RESULT SCREEN */}
      {/* ================================================== */}

      {screen === "result" && result && (
        <section className="result-view">

          <button
            className="back-button"
            onClick={newScan}
          >
            ← &nbsp; Back to Scan
          </button>


          <div className="result-heading">
            <h1>Scan Result</h1>

            <p>
              Scanned on: {formatTimestamp(result.timestamp)}
            </p>
          </div>


          {/* RESULT OVERVIEW */}

          <div className={`result-overview ${result.verdict}`}>

            <div className="verdict-panel">
              <div className="verdict-ring">
                <span>
                  {result.verdict === "genuine"
                    ? "✓"
                    : result.verdict === "counterfeit"
                    ? "×"
                    : "!"}
                </span>
              </div>

              <strong>
                {result.verdict.toUpperCase()}
              </strong>

              <small>
                {result.verdict === "genuine"
                  ? "Medicine Verified"
                  : result.verdict === "counterfeit"
                  ? "Authentication Alert"
                  : "Verification Needed"}
              </small>
            </div>


            <div className="result-main">
              <h2>{result.medicine}</h2>

              <p>
                Batch ID: {result.scan?.batch_id || "Not provided"}
              </p>

              <p>
                Scan ID: {result.scanId || "Not provided"}
              </p>

              <div className="metrics">
                <Metric
                  label="Classification Confidence"
                  value={`${confidence}%`}
                  percent={confidence}
                />

                <Metric
                  label="Anomaly Index"
                  value={
                    result.anomalyPercentage == null
                      ? "N/A"
                      : Number(result.anomalyPercentage).toFixed(2)
                  }
                  percent={anomaly}
                />
              </div>

              <p className="raw-anomaly-score">
                <strong>Raw Mahalanobis Score:</strong>{" "}
                {formatNumber(result.anomalyScore, 4)}
              </p>
            </div>


            <div className="auth-message">
              <b>
                {result.verdict === "genuine"
                  ? "✓"
                  : result.verdict === "counterfeit"
                  ? "×"
                  : "!"}
              </b>

              <div>
                <strong>
                  {result.verdict === "genuine"
                    ? "This medicine is within the genuine reference range."
                    : result.verdict === "counterfeit"
                    ? "This medicine has triggered an authentication alert."
                    : "This medicine requires further verification."}
                </strong>

                <span>
                  {result.verdict === "genuine"
                    ? "The scan passed the current classification and anomaly checks."
                    : "Review the classification confidence and anomaly result before making a decision."}
                </span>
              </div>
            </div>

          </div>


          {/* ANALYSIS GRID */}

          <div className="analysis-grid">

            {/* ACTUAL SPECTRAL READINGS */}

            <div className="spectral-card">
              <h3>Aggregated Spectral Readings</h3>

              <p>
                Channel-wise median values from the 100 sensor readings.
              </p>

              <SpectralChannels reading={aggregatedReading} />
            </div>


            {/* ACTUAL SHAP CONTRIBUTIONS */}

            <div className="features-card">
              <h3>Top Contributing Spectral Channels</h3>

              <ShapExplanation
                channels={result.topChannels}
                status={result.shapStatus}
                summary={result.explanationSummary}
              />
            </div>

          </div>


          {/* CLASSIFICATION PROBABILITIES */}

          <div className="recent-card">
            <h3>Medicine Classification Probabilities</h3>

            {Object.entries(result.probabilities || {}).length === 0 ? (
              <p>No classification probabilities available.</p>
            ) : (
              Object.entries(result.probabilities)
                .sort((a, b) => Number(b[1]) - Number(a[1]))
                .map(([medicine, probability]) => (
                  <div className="feature" key={medicine}>
                    <span>{medicine}</span>

                    <i>
                      <em
                        style={{
                          width: `${Math.max(
                            0,
                            Math.min(100, Number(probability) * 100)
                          )}%`,
                        }}
                      />
                    </i>

                    <b>
                      {(Number(probability) * 100).toFixed(1)}%
                    </b>
                  </div>
                ))
            )}
          </div>


          {/* TEXT EXPLANATION */}

          <div className="recent-card">
            <h3>Authentication Explanation</h3>

            {result.explanationNarrative.length > 0 ? (
              <ul>
                {result.explanationNarrative.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ul>
            ) : (
              <p>No additional explanation available.</p>
            )}

            <p>
              <strong>Classification status:</strong>{" "}
              {result.classificationStatus}
            </p>

            <p>
              <strong>Anomaly status:</strong>{" "}
              {result.anomalyStatus}
            </p>

            <p>
              <strong>Final status:</strong>{" "}
              {result.finalStatus}
            </p>

            <p>
              <strong>Genuine reference threshold:</strong>{" "}
              {formatNumber(result.genuineThreshold, 4)}
            </p>

            <p>
              <strong>Upper anomaly boundary:</strong>{" "}
              {formatNumber(result.counterfeitThreshold, 4)}
            </p>

            <small>
              Anomaly Index is a normalized reference-distance measure,
              not a probability that the medicine is counterfeit.
            </small>
          </div>


          {/* RESULT STATISTICS */}

          <div className="result-stats">

            <div>
              <b>▣</b>

              <span>
                Readings Used

                <strong>
                  {result.scanData.n_readings || REQUIRED_READINGS}
                  {" / "}
                  {REQUIRED_READINGS}
                </strong>
              </span>
            </div>

            <div>
              <b>◷</b>

              <span>
                Stability (CV)

                <strong>
                  {result.scanData.stability_cv == null
                    ? "N/A"
                    : `${(
                        Number(result.scanData.stability_cv) * 100
                      ).toFixed(1)}%`}
                </strong>
              </span>
            </div>

            <div>
              <b>▧</b>

              <span>
                Device

                <strong>PI_001</strong>
              </span>
            </div>

          </div>


          {/* RECENT SCANS */}

          <div className="recent-card">
            <h3>◷ &nbsp;Recent Scans</h3>

            {recentScans.map((scan) => (
              <button
                className="recent-row"
                key={scan.scan_id}
                onClick={() => openRecentScan(scan)}
              >
                <span
                  className={`status-symbol ${
                    String(
                      scan.final_status || "suspicious"
                    ).toLowerCase()
                  }`}
                >
                  ◆
                </span>

                <span>
                  SCN-{String(scan.scan_id).padStart(6, "0")}
                </span>

                <span>
                  {formatTimestamp(scan.timestamp)}
                </span>

                <span>
                  {scan.medicine_name || "Unknown"}
                </span>

                <b
                  className={`status-chip ${
                    String(
                      scan.final_status || "suspicious"
                    ).toLowerCase()
                  }`}
                >
                  {scan.final_status || "SUSPICIOUS"}
                </b>

                <span>
                  {scan.confidence_score == null
                    ? "-"
                    : Number(scan.confidence_score).toFixed(2)}
                </span>

                <span>›</span>
              </button>
            ))}

            {recentScans.length === 0 && (
              <p>No previous scans available.</p>
            )}
          </div>


          {/* RESULT ACTIONS */}

          <div className="result-actions">
            <button
              className="secondary"
              onClick={newScan}
            >
              NEW SCAN
            </button>

            <button
              className="secondary"
              onClick={fetchResult}
            >
              REFRESH RESULT
            </button>
          </div>

          {error && (
            <div className="error">{error}</div>
          )}

        </section>
      )}


      {/* ================================================== */}
      {/* FOOTER */}
      {/* ================================================== */}

      <footer>
        MedGuard Medicine Authentication System
        <span>✦</span>
      </footer>

    </main>
  );
}


// ============================================================
// RENDER APPLICATION
// ============================================================

createRoot(
  document.getElementById("root")
).render(
  <App />
);
