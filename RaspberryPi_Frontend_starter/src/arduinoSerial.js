
const CHANNELS = [
  "F2_425",
  "FZ_450",
  "F3_475",
  "F4_515",
  "F5_550",
  "FY_555",
  "FXL_600",
  "F6_640",
  "F7_690",
  "NIR_855",
  "VIS"
];

const REQUIRED_READINGS = 100;
const BAUD_RATE = 115200;

const wait = (ms) =>
  new Promise((resolve) => setTimeout(resolve, ms));

// --------------------------------------------------
// MEDIAN
// --------------------------------------------------

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);

  if (sorted.length % 2 === 0) {
    return (sorted[middle - 1] + sorted[middle]) / 2;
  }

  return sorted[middle];
}

// --------------------------------------------------
// AGGREGATE 100 READINGS
// --------------------------------------------------

export function aggregateReadings(readings) {
  if (readings.length !== REQUIRED_READINGS) {
    throw new Error(
      `Expected 100 readings, received ${readings.length}.`
    );
  }

  const aggregated = {};

  for (const channel of CHANNELS) {
    const values = readings.map((reading) => {
      const value = Number(reading[channel]);

      if (!Number.isFinite(value)) {
        throw new Error(`Invalid value in channel ${channel}.`);
      }

      return value;
    });

    aggregated[channel] = median(values);
  }

  return aggregated;
}

// --------------------------------------------------
// CAPTURE 100 READINGS FROM ARDUINO
// --------------------------------------------------

export async function captureArduinoReadings(onProgress = () => {}) {
  if (!("serial" in navigator)) {
    throw new Error(
      "Web Serial is not supported. Please use Chrome or Edge."
    );
  }

  let port;
  let reader;
  let writer;

  try {
    // The user must initiate this call by clicking a button.
    port = await navigator.serial.requestPort();

    await port.open({
      baudRate: BAUD_RATE
    });

    // Opening an Uno serial connection usually resets the board.
    await wait(2000);

    const encoder = new TextEncoder();
    const decoder = new TextDecoder();

    writer = port.writable.getWriter();
    reader = port.readable.getReader();

    // Start a new scan.
    await writer.write(encoder.encode("START\n"));

    const readings = [];
    let buffer = "";
    let scanCompleted = false;

    while (!scanCompleted) {
      const { value, done } = await reader.read();

      if (done) {
        throw new Error("Arduino serial connection was closed.");
      }

      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();

        if (!trimmed) continue;

        if (trimmed.startsWith("ERROR:")) {
          throw new Error(trimmed);
        }

        if (trimmed.startsWith("DONE:")) {
          if (readings.length !== REQUIRED_READINGS) {
            throw new Error(
              `Arduino completed with ${readings.length} readings instead of 100.`
            );
          }

          scanCompleted = true;
          break;
        }

        if (trimmed.startsWith("{")) {
          let reading;

          try {
            reading = JSON.parse(trimmed);
          } catch {
            throw new Error("Arduino sent invalid JSON.");
          }

          for (const channel of CHANNELS) {
            if (!Number.isFinite(Number(reading[channel]))) {
              throw new Error(
                `Arduino reading is missing a valid ${channel} value.`
              );
            }
          }

          readings.push(reading);

          onProgress({
            completed: readings.length,
            total: REQUIRED_READINGS
          });

          if (readings.length > REQUIRED_READINGS) {
            throw new Error("Arduino sent more than 100 readings.");
          }
        }
      }
    }

    return readings;

  } finally {
    if (writer) {
      try {
        writer.releaseLock();
      } catch {}
    }

    if (reader) {
      try {
        reader.releaseLock();
      } catch {}
    }

    if (port) {
      try {
        await port.close();
      } catch {}
    }
  }
}
