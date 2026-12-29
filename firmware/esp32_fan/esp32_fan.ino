/* esp32_fan.ino - test bench for the 4-wire laptop fan (ESP32, Arduino IDE).
 *
 *   GPIO25 -> 1k -> base of the S9012 (or 1k -> PWM wire if that wire idles at 3.3 V or less)
 *   GPIO27 <- 1k <- TACH wire, with 10k from GPIO27 to 3V3
 *   GND    -> GND of the fan supply (black wire)
 *
 * Serial monitor, 115200 baud:
 *   0..100   set the speed input in percent
 *   s        sweep 100, 80, 60, 40, 20 % (8 s each), then back to 100 %
 * Output once per second: time_ms,pwm_percent,tach_hz,rpm
 */
#include <Arduino.h>

const int PIN_PWM = 25;
const int PIN_TACH = 27;
const int PWM_HZ = 25000;          // usual speed input frequency of 4-wire fans
const int PWM_BITS = 8;
const int PULSES_PER_REV = 2;      // checked against the accelerometer: 67 Hz -> about 134 Hz here
const uint32_t MIN_PULSE_US = 1000; // shorter pulses are noise (1 kHz would be 30,000 rpm)

volatile uint32_t pulses = 0;
volatile uint32_t lastUs = 0;
volatile uint32_t firstUs = 0;
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

int duty = 100;
bool sweeping = false;
int sweepStep = 0;
uint32_t sweepT0 = 0;
uint32_t reportT0 = 0;
const int SWEEP[] = {100, 80, 60, 40, 20};
const int SWEEP_N = sizeof(SWEEP) / sizeof(SWEEP[0]);
const uint32_t SWEEP_MS = 8000;

void IRAM_ATTR onTach() {
  uint32_t now = micros();
  portENTER_CRITICAL_ISR(&mux);
  if (now - lastUs >= MIN_PULSE_US) {
    if (pulses == 0) firstUs = now;
    pulses = pulses + 1;
    lastUs = now;
  }
  portEXIT_CRITICAL_ISR(&mux);
}

void setDuty(int percent) {
  duty = constrain(percent, 0, 100);
  int value = (duty * ((1 << PWM_BITS) - 1) + 50) / 100;
  if (duty == 100) value = 1 << PWM_BITS;   // constant high
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(PIN_PWM, value);
#else
  ledcWrite(0, value);
#endif
}

void setup() {
  Serial.begin(115200);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PIN_PWM, PWM_HZ, PWM_BITS);
#else
  ledcSetup(0, PWM_HZ, PWM_BITS);
  ledcAttachPin(PIN_PWM, 0);
#endif
  setDuty(100);
  pinMode(PIN_TACH, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_TACH), onTach, FALLING);
  reportT0 = millis();
  Serial.println("time_ms,pwm_percent,tach_hz,rpm");
}

void readCommand() {
  if (!Serial.available()) return;
  String s = Serial.readStringUntil('\n');
  s.trim();
  if (s.length() == 0) return;
  if (s == "s") {
    sweeping = true;
    sweepStep = 0;
    sweepT0 = millis();
    setDuty(SWEEP[0]);
    return;
  }
  for (unsigned int i = 0; i < s.length(); i++)
    if (!isDigit(s[i])) { Serial.println("# type 0..100 or s"); return; }
  sweeping = false;
  setDuty(s.toInt());
}

void updateSweep() {
  if (!sweeping || millis() - sweepT0 < SWEEP_MS) return;
  sweepT0 = millis();
  if (++sweepStep >= SWEEP_N) {
    sweeping = false;
    setDuty(100);
    Serial.println("# sweep finished");
  } else {
    setDuty(SWEEP[sweepStep]);
  }
}

void report() {
  if (millis() - reportT0 < 1000) return;
  reportT0 += 1000;
  portENTER_CRITICAL(&mux);
  uint32_t n = pulses, a = firstUs, b = lastUs;
  pulses = 0;
  portEXIT_CRITICAL(&mux);
  // n pulses span n-1 periods: more precise than counting pulses per second
  float hz = (n >= 2 && b != a) ? (n - 1) * 1e6f / (float)(b - a) : 0.0f;
  Serial.printf("%lu,%d,%.1f,%.0f\n", (unsigned long)millis(), duty, hz, hz * 60.0f / PULSES_PER_REV);
}

void loop() {
  readCommand();
  updateSweep();
  report();
}
