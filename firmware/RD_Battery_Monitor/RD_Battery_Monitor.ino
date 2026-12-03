// RD_Battery_Monitor: the pack's voltage, current and temperature over Wi-Fi.
//
// A Wemos D1 mini (ESP8266) with an INA228 module on the pack, fed by a Pololu D36V6F5 (5 V from the pack's 42 V).
// The board's power switch works on the regulator's SHDN pin and needs nothing from this sketch.
// Wiring: schematic.svg and README.md beside this sketch.
//
// Every 250 ms it sends one JSON datagram, {"Voltage": V, "Current": mA, "Temperature": degC}, to the robot PC's
// UDP port 8889 (rd_base's battery_monitor reads them) and prints the same line on serial at 115200.
//
// The LED: a short flash every 2 s = all well; slow blink = no Wi-Fi; fast blink = no INA228 or no pack voltage.
//
// Arduino IDE: board "LOLIN(WEMOS) D1 R2 & mini", library "INA228" by Rob Tillaart (written against 0.4.1).

#include <ESP8266WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include "INA228.h"

// Wi-Fi name and password. Put the real ones in secrets.h beside this sketch (not tracked by git):
//   #define WIFI_SSID "..."
//   #define WIFI_PASSWORD "..."
//   #define RECEIVER_IP "192.168.11.80"      // optional: where the datagrams go
#if __has_include("secrets.h")
#include "secrets.h"
#endif
#ifndef WIFI_SSID
#define WIFI_SSID "YOUR_WIFI_SSID"
#endif
#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#endif
#ifndef RECEIVER_IP
#define RECEIVER_IP "192.168.11.80"           // the robot PC
#endif
const uint16_t RECEIVER_PORT = 8889;          // robot.yaml battery.ports.udp
const char* BOARD_NAME = "rd-battery";        // its name on the network

// Pins, by GPIO number (the D1 mini's own label in the comment).
const uint8_t SCL_GPIO = 5;                   // D1: INA228 SCL
const uint8_t SDA_GPIO = 4;                   // D2: INA228 SDA
const uint8_t LED_GPIO = 2;                   // D4: the board's own LED, lit when low

// The INA228 module.
const uint8_t INA_ADDRESS = 0x40;             // A0 and A1 pads to ground
const float SHUNT_OHM = 0.002;                // its R002 shunt
const float MAX_CURRENT_A = 20.0;             // where the current reading stops counting, not what the module may carry
                                              // (10 A continuous)
const float MIN_PACK_V = 5.0;                 // less than this on VBUS is no pack at all (the bench, on USB): nothing is
                                              // sent, or the robot would announce a flat battery

const uint32_t REPORT_MS = 250;
const uint32_t INA_RETRY_MS = 2000;
const uint8_t INA_FAILS = 4;                  // failed readings in a row before the INA228 is set up again

INA228 ina(INA_ADDRESS);
WiFiUDP udp;
IPAddress receiver;

bool inaReady = false;
bool packSeen = false;
bool online = false;
uint8_t inaFails = 0;
uint32_t lastReport = 0;
uint32_t nextInaTry = 0;
uint32_t lastNote = 0;

bool startIna() {
  if (!ina.begin()) return false;
  if (ina.setMaxCurrentShunt(MAX_CURRENT_A, SHUNT_OHM) != 0) return false;
  // 64 conversions of about 1 ms each for bus, shunt and temperature: a fresh reading every 0.2 s, with the motors'
  // ripple averaged out of it.
  ina.setAverage(INA228_64_SAMPLES);
  return ina.getLastError() == 0;
}

// One reading: to serial always, to the robot when there is Wi-Fi.
void report(uint32_t now) {
  if (!inaReady) {
    if ((int32_t)(now - nextInaTry) < 0) return;
    nextInaTry = now + INA_RETRY_MS;
    inaReady = startIna();
    inaFails = 0;
    if (!inaReady) {
      Serial.println(F("INA228 does not answer at 0x40 (wiring, address pads?)"));
      return;
    }
    Serial.println(F("INA228 ready"));
  }

  // A reading the chip did not answer comes back as 0, with only getLastError() to say so.
  float volts = ina.getBusVoltage();
  bool failed = ina.getLastError() != 0;
  float milliamps = ina.getMilliAmpere();
  failed = (ina.getLastError() != 0) || failed;
  float celsius = ina.getTemperature();
  failed = (ina.getLastError() != 0) || failed;
  if (failed) {
    if (++inaFails >= INA_FAILS) {
      inaReady = false;
      Serial.println(F("INA228 stopped answering"));
    }
    return;
  }
  inaFails = 0;

  packSeen = volts >= MIN_PACK_V;
  if (!packSeen) {
    if (now - lastNote >= 2000) {
      lastNote = now;
      Serial.println(F("no pack voltage on VBUS: nothing sent"));
    }
    return;
  }

  char v[16], a[16], t[16], line[96];
  dtostrf(volts, 0, 3, v);
  dtostrf(milliamps, 0, 1, a);
  dtostrf(celsius, 0, 1, t);
  snprintf(line, sizeof(line), "{\"Voltage\":%s,\"Current\":%s,\"Temperature\":%s}", v, a, t);
  Serial.println(line);
  if (WiFi.status() == WL_CONNECTED) {
    udp.beginPacket(receiver, RECEIVER_PORT);
    udp.print(line);
    udp.endPacket();
  }
}

void showLed(uint32_t now) {
  bool lit;
  if (!inaReady || !packSeen) lit = (now % 250) < 125;
  else if (WiFi.status() != WL_CONNECTED) lit = (now % 1000) < 500;
  else lit = (now % 2000) < 30;
  digitalWrite(LED_GPIO, lit ? LOW : HIGH);
}

void setup() {
  pinMode(LED_GPIO, OUTPUT);
  digitalWrite(LED_GPIO, LOW);

  Serial.begin(115200);
  Serial.println();
  Serial.println(F("RD_Battery_Monitor"));

  Wire.begin(SDA_GPIO, SCL_GPIO);
  if (!receiver.fromString(RECEIVER_IP)) Serial.println(F("RECEIVER_IP is not an address"));

  WiFi.persistent(false);                     // the name and password are in the sketch: do not wear the flash with them
  WiFi.mode(WIFI_STA);
  WiFi.hostname(BOARD_NAME);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);       // joins in the background: readings go to serial meanwhile
  udp.begin(RECEIVER_PORT);
}

void loop() {
  uint32_t now = millis();

  if (now - lastReport >= REPORT_MS) {
    lastReport = now;
    report(now);
  }

  bool up = WiFi.status() == WL_CONNECTED;
  if (up != online) {
    online = up;
    if (up) {
      Serial.print(F("Wi-Fi up, sending to "));
      Serial.print(receiver);
      Serial.print(F(" from "));
      Serial.println(WiFi.localIP());
    } else {
      Serial.println(F("Wi-Fi lost"));
    }
  }

  showLed(now);
  delay(2);                                   // lets the Wi-Fi stack run and the chip idle
}
