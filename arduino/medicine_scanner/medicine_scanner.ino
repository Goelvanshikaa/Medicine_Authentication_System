
#include <Wire.h>
#include <AS7343_7Semi.h>

AS7343_7Semi as7343;

const unsigned long BAUD_RATE = 115200;
const int REQUIRED_READINGS = 100;
const int MAX_ATTEMPTS = 120;

// --------------------------------------------------
// INITIALIZATION
// --------------------------------------------------

void setup() {
  Serial.begin(BAUD_RATE);
  delay(500);

  if (!as7343.begin()) {
    Serial.println("ERROR:SENSOR_NOT_FOUND");

    while (true) {
      delay(1000);
    }
  }

  as7343.powerOn();

  // Configure all 18 Auto-SMUX slots.
  as7343.configureAutoSMUX();

  // Use the same integration preset as your previous sketch:
  // ATIME = 29, ASTEP = 599.
  as7343.setIntegration();

  // Keep gain fixed across all scans.
  as7343.setGain(AS7343_7Semi::Gain::X64);

  Serial.println("STATUS:READY");
}

// --------------------------------------------------
// SEND ONE MEASUREMENT AS JSON
// --------------------------------------------------

void sendReading() {
  Serial.print("{");

  Serial.print("\"F2_425\":");
  Serial.print(as7343.violetBlue_F2());

  Serial.print(",\"FZ_450\":");
  Serial.print(as7343.blue_FZ());

  Serial.print(",\"F3_475\":");
  Serial.print(as7343.blueCyan_F3());

  Serial.print(",\"F4_515\":");
  Serial.print(as7343.green_F4());

  Serial.print(",\"F5_550\":");
  Serial.print(as7343.greenYellow_F5());

  Serial.print(",\"FY_555\":");
  Serial.print(as7343.yellowGreen_FY());

  Serial.print(",\"FXL_600\":");
  Serial.print(as7343.orange_FXL());

  Serial.print(",\"F6_640\":");
  Serial.print(as7343.red_F6());

  Serial.print(",\"F7_690\":");
  Serial.print(as7343.deepRed_F7());

  Serial.print(",\"NIR_855\":");
  Serial.print(as7343.nearInfrared_NIR());

  Serial.print(",\"VIS\":");
  Serial.print(as7343.getVIS());

  Serial.println("}");
}

// --------------------------------------------------
// COLLECT 100 VALID READINGS
// --------------------------------------------------

void performScan() {
  int successfulReadings = 0;
  int attempts = 0;

  Serial.println("STATUS:SCANNING");

  while (
    successfulReadings < REQUIRED_READINGS &&
    attempts < MAX_ATTEMPTS
  ) {
    attempts++;

    // read() starts a measurement and updates the getters.
    if (!as7343.read()) {
      continue;
    }

    sendReading();

    successfulReadings++;

    delay(20);
  }

  if (successfulReadings == REQUIRED_READINGS) {
    Serial.println("DONE:100");
  } else {
    Serial.print("ERROR:INSUFFICIENT_READINGS:");
    Serial.println(successfulReadings);
  }

  Serial.println("STATUS:READY");
}

// --------------------------------------------------
// WAIT FOR FRONTEND COMMAND
// --------------------------------------------------

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "START") {
      performScan();
    }
  }
}
