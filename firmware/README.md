# Fan demonstrator

A small TinyMLOps loop on real hardware: a laptop fan, an STM32F407G-DISC1 and an ESP32.
The network on the F407 reads the accelerometer of the board and says if the fan is
normal, unbalanced or has a blocked air outlet. The ESP32 sets the PWM and measures the
fan speed. The network never sees the speed, so the monitoring agent can use it as
independent evidence.

| Step | Files |
|---|---|
| Record labelled data | `firmware/accel_capture`, `firmware/esp32_fan`, `scripts/record_accel.py`, `scripts/record_fan.py` |
| Train | `scripts/train_fan_model.py` |
| Run and check on the board | `firmware/fan_monitor`, `scripts/fan_monitor.py` |
| Monitor | `src/assistant/monitor_agent.py`, `scripts/fan_agent.py` |
| Retrain, compare, install, restore | `src/assistant/retrain_agent.py`, `scripts/fan_retrain.py` |

The agents are LangGraph graphs. Measurements, diagnosis and decisions are plain code. The
local LLM (qwen3:4b, optional) only writes the explanation, and its text is checked before
it is shown. A person confirms every label and every installation.

## Wiring

- ESP32 GPIO25 -> 1k -> PWM wire of the fan (it must idle at 3.3 V or less)
- ESP32 GPIO27 <- 1k <- TACH wire, with 10k from GPIO27 to 3V3
- ESP32 GND, fan GND and supply GND together
- F407: only the ST-LINK USB cable. Data and results are read over SWD.

## Use

```
python scripts/record_accel.py setup    --project <CubeMX project> --work <capture>
python scripts/record_fan.py            --work <capture> --label fan_normal --volts 3.90 --mounting 1
python scripts/train_fan_model.py       --work <capture> --train 1,2 --test 3 --out <model>
stedgeai generate -m <model>/fan_cnn.tflite --target stm32f4 --name network --output <model>/generated
python scripts/fan_monitor.py setup     --project <CubeMX project> --work <model> --capture-work <capture>
python scripts/fan_monitor.py check     --work <model>
python scripts/fan_agent.py reference   --work <model> --capture-work <capture> --mountings 1,2
python scripts/fan_agent.py check       --work <model> --volts 3.90
python scripts/fan_retrain.py           --work <model> --capture-work <capture> --project <CubeMX project> --train 1,2,3 --test 4
```

`fan_retrain.py --fault-test` installs a copy of the active network with all weights set to 0 and checks
that the board check notices it and that the active network comes back.

A new network is installed only if it beats the active one and the two vibration limits of
`scripts/fan_baseline.py` on the test mountings. `fan_retrain.py --review` checks the active network against them.

Labels: `fan_normal`, `fan_unbalanced`, `fan_outlet_blocked`. Use a new mounting number each time
the board is fixed again, and test only on mountings that were not used for training.
