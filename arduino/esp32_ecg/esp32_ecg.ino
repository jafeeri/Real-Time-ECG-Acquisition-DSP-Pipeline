/*
 * ECG streamer for ESP32-S3 + AD8232
 * --------------------------------------------------------
 * Wiring (AD8232  ->  ESP32-S3 DevKitC-1 N16R8):
 *    AD8232 GND     -> ESP32 GND
 *    AD8232 3.3V    -> ESP32 3V3
 *    AD8232 OUTPUT  -> ESP32 GPIO1   (ADC1_CH0, 12-bit ADC, 0..3.3V)
 *    AD8232 LO+     -> ESP32 GPIO4   (lead-off detect, optional)
 *    AD8232 LO-     -> ESP32 GPIO5   (lead-off detect, optional)
 *    AD8232 SDN     -> leave open OR tie HIGH to keep the chip awake
 *
 * Electrode placement (snap-on, lead colour):
 *    RA (red   )  -> just below the right collarbone
 *    LA (yellow)  -> just below the left  collarbone
 *    RL (green )  -> lower-left rib cage (reference / driven right leg)
 *
 * Output:
 *    One ASCII integer per line at 250 Hz over USB serial @ 115200 baud,
 *    e.g.
 *        1842
 *        1855
 *        ...
 *    The Python dashboard decodes these as raw ADC counts (0..4095).
 *
 *    If the AD8232 lead-off detector trips (electrode disconnected),
 *    the firmware sends "0" until the leads are reconnected.
 *
 * Sampling is paced by micros() so jitter is below 50 us even when the
 * USB CDC pipe stalls briefly.
 */

#define ECG_PIN     1     // GPIO1 (ADC1_CH0)
#define LO_PLUS     4     // AD8232 LO+
#define LO_MINUS    5     // AD8232 LO-

#define SAMPLE_HZ   250
const uint32_t PERIOD_US = 1000000UL / SAMPLE_HZ;

uint32_t next_us = 0;

void setup() {
  Serial.begin(115200);
  // ESP32-S3 ADC: 12-bit (0..4095), 0..3.3V with default attenuation
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  pinMode(LO_PLUS,  INPUT);
  pinMode(LO_MINUS, INPUT);

  // Wait for the host to open the serial port — useful when running
  // straight after upload so the first samples don't get dropped.
  while (!Serial && millis() < 3000) { delay(10); }

  next_us = micros();
}

void loop() {
  // Pace the sampler.
  uint32_t now = micros();
  if ((int32_t)(now - next_us) < 0) return;
  next_us += PERIOD_US;

  int v;
  // If either lead-off line is HIGH the electrode contact is broken.
  if (digitalRead(LO_PLUS) == HIGH || digitalRead(LO_MINUS) == HIGH) {
    v = 0;
  } else {
    v = analogRead(ECG_PIN);     // 0..4095
  }

  Serial.println(v);
}
