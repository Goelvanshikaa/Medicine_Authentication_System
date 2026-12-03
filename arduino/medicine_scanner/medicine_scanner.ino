
#include <Wire.h>
#include <Adafruit_AS7343.h>

Adafruit_AS7343 as7343;

const unsigned long BAUD_RATE = 115200;
const int REQUIRED_READINGS = 100;
const int MAX_ATTEMPTS = 120;

// --------------------------------------------------
// INITIALIZATION
// --------------------------------------------------

void setup() {
  Serial.begin(BAUD_RATE);
  Wire.begin();

  if (!as7343.begin()) {
    Serial.println("ERROR:SENSOR_NOT_FOUND");
    while (true) {
      delay(1000);
    }
  }

  as7343.setGain(AS7343_GAIN_64X);
  as7343.setATIME(29);
  as7343.setASTEP(599);

  Serial.println("STATUS:READY");
}

// --------------------------------------------------
// SEND ONE MEASUREMENT AS JSON
// --------------------------------------------------

void sendReading(uint16_t values[18]) {
  Serial.print("{");

  Serial.print("\"F2_425\":");
  Serial.print(values[AS7343_CHANNEL_F2]);

  Serial.print(",\"FZ_450\":");
  Serial.print(values[AS7343_CHANNEL_FZ]);

  Serial.print(",\"F3_475\":");
  Serial.print(values[AS7343_CHANNEL_F3]);

  Serial.print(",\"F4_515\":");
  Serial.print(values[AS7343_CHANNEL_F4]);

  Serial.print(",\"F5_550\":");
  Serial.print(values[AS7343_CHANNEL_F5]);

  Serial.print(",\"FY_555\":");
  Serial.print(values[AS7343_CHANNEL_FY]);

  Serial.print(",\"FXL_600\":");
  Serial.print(values[AS7343_CHANNEL_FXL]);

  Serial.print(",\"F6_640\":");
  Serial.print(values[AS7343_CHANNEL_F6]);

  Serial.print(",\"F7_690\":");
  Serial.print(values[AS7343_CHANNEL_F7]);

  Serial.print(",\"NIR_855\":");
  Serial.print(values[AS7343_CHANNEL_NIR]);

  Serial.print(",\"VIS\":");
  Serial.print(values[AS7343_CHANNEL_VIS]);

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

    uint16_t values[18] = {0};

    bool success = as7343.readAllChannels(values);

    if (!success) {
      continue;
    }

    sendReading(values);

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
