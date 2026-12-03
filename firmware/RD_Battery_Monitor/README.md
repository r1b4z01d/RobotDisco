# RD_Battery_Monitor

A Wemos D1 mini (ESP8266) with an INA228 module on the pack. Every 250 ms it sends one JSON datagram,
`{"Voltage": V, "Current": mA, "Temperature": degC}`, to the robot PC's UDP port 8889, where rd_base's
`battery_monitor` turns them into `/battery` and the low-battery warnings. It prints the same line on serial at
115200. It has its own power switch, so it does not drain the pack while the robot is stored.

![wiring](schematic.svg)

## Parts

| Ref | Part | Note |
|---|---|---|
| U1 | Wemos D1 mini | |
| U2 | Pololu D36V6F5, 5 V 600 mA step-down (#3792) | 50 V maximum in; the pack is 42 V full |
| U3 | INA228 module, R002 shunt | address 0x40 (A0 and A1 pads to ground); 10 A continuous |
| SW1 | latching switch (toggle, or push-on push-off) | open = on, closed = off; it carries microamps |
| F1 | fuse, 0.5 A fast, in an inline holder | close to where the monitor taps the pack |
| R1 | 22 Ω, 0.5 W | with C1 it keeps switching spikes on the bus away from the regulator |
| C1 | 47 µF, 63 V, electrolytic | right at the regulator; Pololu asks for 33 µF or more above 28 V |

## Wiring

| From | To |
|---|---|
| pack + | INA228 IN+ |
| INA228 IN− | the robot's + ; INA228 VBUS (unless the board already joins them); F1 |
| F1, then R1 | C1 +, regulator VIN |
| regulator SHDN | SW1, its other end to ground |
| regulator VOUT | D1 mini 5V |
| D1 mini 3V3 | INA228 VCC (not 5 V: the I2C lines must stay at 3.3 V) |
| D1 mini D1 | INA228 SCL |
| D1 mini D2 | INA228 SDA |
| pack − | regulator GND, D1 mini G, INA228 GND, C1 −, SW1 |

The monitor taps the pack on the robot's side of the shunt, so its own 15 mA or so is in the reading.

## The power switch

Pololu: "The SHDN pin can be driven low (under 1.25 V) to turn off the output", and the regulator is enabled when
the pin is left open. So the switch goes from SHDN to ground and needs no other parts.

- **Open: on.** The regulator's own pull-up on SHDN enables it.
- **Closed: off.** SHDN is at 0 V. The regulator is shut down and the board draws microamps.
- An open switch's wire is held up by microamps only: keep the wires short and away from the motor leads. Pololu
  does not say what voltage an open SHDN pin rises to, so treat that wire as possibly at the pack's voltage.
- While the switch is off the robot gets no battery readings and gives no low-battery warnings.
- On USB the board runs whatever the switch says.

The sketch has no part in this. The LED: a short flash every 2 s is all well; a slow blink is no Wi-Fi; a fast
blink is no INA228 or no pack voltage on VBUS.

## Before the first power-up

With the D1 mini not yet fitted, on the pack: VOUT reads 5 V with the switch open and 0 V with it closed. Then
fit the D1 mini and the INA228.

## Flashing

Arduino IDE with the esp8266 boards package: board "LOLIN(WEMOS) D1 R2 & mini", library "INA228" by Rob Tillaart.
Put the Wi-Fi name and password in `secrets.h` beside the sketch (git ignores it):

```cpp
#define WIFI_SSID "..."
#define WIFI_PASSWORD "..."
#define RECEIVER_IP "192.168.11.80"   // optional: the robot PC is the default
```

Flashing over USB works with or without the pack connected. With no pack voltage on VBUS (the bench, on USB) the
sketch sends nothing, so the robot does not announce a flat battery.
