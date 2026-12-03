# firmware/

`AmazingHand/`: the 8-DOF hand, as a submodule of the fork `r1b4z01d/AmazingHand` (CAD, ESP32 firmware
with the UDP `:8766` / TCP `:8765` line protocol, demos). Flashing is manual (Arduino IDE / PlatformIO,
see its README); rd_arm's hand node is the only client on the robot.

`RD_Battery_Monitor/`: a Wemos D1 mini (ESP8266) with an INA228 (I2C address 0x40, 2 mOhm shunt) on the battery, fed
by a 5 V step-down from the pack and switched on and off by its own switch. Every 250 ms it sends one JSON datagram,
`{"Voltage": V, "Current": mA, "Temperature": degC}`, over UDP to port 8889 (rd_base's `battery_monitor` reads them)
and prints the same line on serial at 115200. Schematic, parts, the checks before the first power-up and flashing
(Arduino IDE; library INA228; Wi-Fi name and password in an untracked `secrets.h`): its README.
