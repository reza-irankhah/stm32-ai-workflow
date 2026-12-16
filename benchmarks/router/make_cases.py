#!/usr/bin/env python3
"""Writes cases.jsonl: the labelled set for scripts/router_bench.py.

Each case: id, cat, lang, history (earlier turns), message (the turn being
routed), profile (persistent user profile, or {}), expected, also_ok.
expected is one of firmware, ai_analysis, integration, web_research, chat,
clarify ("clarify" = the router should ask; the graph calls this "unknown").
also_ok lists other answers that are defensible (lenient scoring).

Edit the lists below and re-run: python benchmarks/router/make_cases.py
"""
import json
from pathlib import Path

PROFILE = {
    "board_name": "STM32F407G-DISC1",
    "mcu_series": "STM32F4",
    "last_model": "sine.tflite",
    "last_project_path": "E:\\LandGraph_Lab\\clean_f407_ws\\F407_Clean_Sine",
}

# Earlier turns used by the contextual cases.
H = {
    "after_integration": [
        {"role": "user", "content": "Integrate E:\\LandGraph_Lab\\russo_sine_demo\\generated into E:\\LandGraph_Lab\\clean_f407_ws\\F407_Clean_Sine"},
        {"role": "assistant", "content": "AI code successfully integrated into the firmware. Copied 3 .c and 4 .h files, main.c modified. Build check: PASS after 1 repair (added ../Middlewares/ST/AI/Inc to the include paths, linked NetworkRuntime1020_CM4_GCC.a). Board test: RUNNING, inference count rose from 35051 to 121225."},
    ],
    "after_analysis": [
        {"role": "user", "content": "Analyze sine.tflite for stm32f407"},
        {"role": "assistant", "content": "Analysis done for sine.tflite on stm32f407: RAM 1.2 KB, flash 3.4 KB, 400 MACC. Validation OK (l2r 0.002). C code generated in st_ai_output/generated."},
    ],
    "after_research": [
        {"role": "user", "content": "Compare TFLite Micro and X-CUBE-AI"},
        {"role": "assistant", "content": "Summary: 1) TFLite Micro is portable and open source, interprets the model at runtime. 2) X-CUBE-AI compiles the model to optimized C for STM32, usually faster and smaller in RAM. 3) X-CUBE-AI supports more layer types after conversion."},
    ],
    "after_firmware": [
        {"role": "user", "content": "Create a firmware project for the STM32F407G-DISC1 with USART2"},
        {"role": "assistant", "content": "Project MySTM32Project generated for STM32F407VGTx with STM32CubeIDE at E:\\LandGraph_Lab\\projects\\MySTM32Project. Peripherals: USART2 115200 8N1, GPIO LEDs."},
    ],
    "after_error": [
        {"role": "user", "content": "Integrate the generated code into F407_Clean_Sine"},
        {"role": "assistant", "content": "Build check failed: ai_platform.h is not on any include path. Add the folder that holds ai_platform.h to MCU GCC Compiler > Include paths."},
    ],
}

cases = []


def add(cat, message, expected, also_ok=(), history=None, profile=None, lang="en"):
    n = sum(1 for c in cases if c["cat"] == cat) + 1
    cases.append({
        "id": f"{cat}-{n:02d}", "cat": cat, "lang": lang,
        "history": H[history] if history else [], "history_key": history or "",
        "message": message, "profile": profile or {},
        "expected": expected, "also_ok": list(also_ok),
    })


# --- single-turn, one clear workflow ---------------------------------------
for m in [
    "Create a new STM32CubeIDE project for the STM32F407G-DISC1",
    "Generate firmware for a Nucleo-F401RE with USART2 at 115200 baud",
    "I need a CubeMX project for STM32L476 with I2C1 and SPI2 enabled",
    "Set up a blank firmware project for the F746 Discovery",
    "Make a .ioc for STM32H743 with the system clock at 400 MHz",
    "Generate a project for my board with the default toolchain",
    "Create firmware that blinks the green LED on the F407 Discovery",
    "Start a new STM32 project called SensorNode for the STM32G431",
    "Can you generate the CubeMX project for a Nucleo-L432KC using the Makefile toolchain?",
    "Initialize an STM32F401 project with ADC1 on PA0",
]:
    add("single", m, "firmware")

for m in [
    "Analyze my model C:\\models\\sine.tflite for the STM32F407",
    "Find a small keyword spotting model that fits in 256 KB of RAM",
    "Run stedgeai analyze on mobilenet_v2.h5 for stm32f4",
    "Validate the generated network against the original Keras model",
    "Download a person detection model and check if it fits the F746",
    "Generate C code for this ONNX model with high compression: E:\\models\\har.onnx",
    "I want an anomaly detection model for vibration data on an STM32L4",
    "Check the RAM and flash footprint of my CNN for the F401",
    "Quantize and analyze resnet8.h5 for STM32H7",
    "Suggest a model for gesture recognition from accelerometer data and analyze it",
]:
    add("single", m, "ai_analysis")

for m in [
    "Integrate E:\\LandGraph_Lab\\russo_sine_demo\\generated into the project at E:\\LandGraph_Lab\\clean_f407_ws\\F407_Clean_Sine",
    "Put the generated network code into my CubeIDE project and call it from main.c",
    "Merge the AI code into the firmware I generated earlier",
    "Add network.c and network_data.c to my F401 project and link the runtime library",
    "Wire the model inference into the main loop of my firmware",
    "Copy the X-CUBE-AI output into the STM32 project and make it build",
    "Integrate the sine model into F407_Clean_Sine and flash it to the board",
    "Combine my firmware project and the AI code, then check that it compiles",
    "Hook the generated AI library into main.c so it runs every loop",
    "Integrate the model code at ./generated into ./firmware/MyProject",
]:
    add("single", m, "integration")

for m in [
    "How do I convert a PyTorch model to TFLite?",
    "What's the difference between X-CUBE-AI and TensorFlow Lite Micro?",
    "Explain int8 quantization and its effect on accuracy",
    "Find documentation on the STM32F4 DMA controller",
    "What are common causes of a HardFault after adding a neural network?",
    "Best practices for reducing activation memory on Cortex-M4",
    "Which STM32 boards have the most RAM for running CNNs?",
    "How does ST Edge AI handle unsupported layers?",
    "Compare CMSIS-NN and the ST AI runtime in terms of speed",
    "Search for tutorials on deploying keyword spotting on STM32",
]:
    add("single", m, "web_research")

for m in [
    "Hi!", "Who are you?", "Thanks, that's all for today", "What can you do?",
    "Good morning", "lol nice", "Are you running locally or in the cloud?", "ok",
]:
    add("single", m, "chat")

# --- recall: needs the profile, should be chat ------------------------------
for m in [
    "Which board was I using?", "What did we do last time?",
    "What was the last model I worked with?", "Remind me where my project is",
    "Do you remember my favorite board?", "What's in my profile?",
]:
    add("recall", m, "chat", profile=PROFILE)

# --- keyword traps: the keywords point one way, the intent another ----------
add("trap", "Explain what firmware is, in simple terms", "web_research", ["chat"])
add("trap", "How does CubeMX generate the HAL initialization code?", "web_research")
add("trap", "What does 'integration testing' mean for embedded projects?", "web_research", ["chat"])
add("trap", "Hi, generate a firmware project for the F407 Discovery", "firmware")
add("trap", "Hello! Please integrate the sine model into my F407 project", "integration")
add("trap", "I read a paper about neural networks on MCUs, what are the main ideas?", "web_research", ["chat"])
add("trap", "My friend says AI on microcontrollers is useless, what do you think?", "chat", ["web_research"])
add("trap", "Do you remember the model we analyzed? Integrate it into the F407 project", "integration", profile=PROFILE)
add("trap", "Thanks for the firmware! Now analyze sine.tflite for the same board", "ai_analysis")
add("trap", "What is a .ioc file?", "web_research", ["chat"])
add("trap", "Can you search the web for the latest STM32CubeIDE version?", "web_research")
add("trap", "Don't generate anything, just tell me how linking a static library works in CubeIDE", "web_research", ["chat"])

# --- contextual follow-ups that are about the previous answer -> chat --------
for hk, items in {
    "after_integration": [
        ("thanks!", ()), ("why did it need a repair?", ()),
        ("what did you change in the .cproject?", ()), ("how long did the whole thing take?", ()),
        ("is it still running on the board now?", ()), ("can you explain that in simpler words?", ()),
        ("ok and what does RUNNING mean exactly?", ("web_research",)),
    ],
    "after_analysis": [
        ("is that good?", ()), ("what does MACC mean here?", ("web_research",)),
        ("so it fits?", ()), ("compared to the last one, is it smaller?", ()), ("great, thanks", ()),
    ],
    "after_research": [
        ("which one would you pick for my thesis?", ()), ("can you shorten that?", ()),
        ("and the second point, what did you mean?", ()), ("makes sense", ()),
    ],
    "after_firmware": [
        ("where did you save it?", ()), ("did it include USART2?", ()),
        ("why STM32CubeIDE and not Makefile?", ("web_research",)), ("perfect", ()),
    ],
    "after_error": [
        ("why?", ()), ("what does that error mean?", ("web_research",)), ("is that my fault or yours?", ()),
    ],
}.items():
    for m, ok in items:
        add("ctx_chat", m, "chat", ok, history=hk)

# --- contextual follow-ups that start or continue a workflow ----------------
add("ctx_flow", "now integrate it into my F407 project", "integration", history="after_analysis")
add("ctx_flow", "generate the C code for it", "ai_analysis", history="after_analysis")
add("ctx_flow", "now put the sine model into that project", "integration", history="after_firmware")
add("ctx_flow", "do the same with the F401 project at E:\\proj\\F401_Sine", "integration", history="after_integration")
add("ctx_flow", "ok, find me a model for keyword spotting then", "ai_analysis", history="after_research")
add("ctx_flow", "add I2C1 to it and regenerate", "firmware", history="after_firmware")
add("ctx_flow", "fix it and rebuild", "integration", history="after_error")
add("ctx_flow", "now analyze a bigger model for the same board", "ai_analysis", history="after_integration")
add("ctx_flow", "search more about CMSIS-NN", "web_research", history="after_research")
add("ctx_flow", "how do I reduce the RAM further?", "web_research", ["chat"], history="after_analysis")

# --- Italian ----------------------------------------------------------------
add("italian", "Ciao!", "chat", lang="it")
add("italian", "Crea un progetto firmware per la scheda STM32F407G-DISC1", "firmware", lang="it")
add("italian", "Analizza il modello sine.tflite per stm32f4", "ai_analysis", lang="it")
add("italian", "Integra il codice AI nel progetto F407_Clean_Sine", "integration", lang="it")
add("italian", "Come si converte un modello Keras in TFLite?", "web_research", lang="it")
add("italian", "Che scheda stavo usando?", "chat", profile=PROFILE, lang="it")
add("italian", "grazie, perfetto", "chat", lang="it")
add("italian", "perché ha dovuto riparare il progetto?", "chat", history="after_integration", lang="it")
add("italian", "ora integralo nel progetto F407", "integration", history="after_analysis", lang="it")
add("italian", "Cerca documentazione sul DMA degli STM32", "web_research", lang="it")

# --- ambiguous with no context: asking back is right ------------------------
add("ambiguous", "do it", "clarify", ["chat"])
add("ambiguous", "the model", "clarify", ["chat"])
add("ambiguous", "STM32", "clarify", ["chat"])
add("ambiguous", "help", "clarify", ["chat"])
add("ambiguous", "again", "clarify", ["chat"])
add("ambiguous", "F407", "clarify", ["chat", "firmware"])
add("ambiguous", "check it", "clarify", ["chat"])
add("ambiguous", "run", "clarify", ["chat"])
add("ambiguous", "my board", "clarify", ["chat"])
add("ambiguous", "fix the error", "clarify", ["chat"])
add("ambiguous", "the other one", "clarify", ["chat"])

out = Path(__file__).with_name("cases.jsonl")
with out.open("w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    from collections import Counter
    print(f"{len(cases)} cases -> {out}")
    print("by expected:", dict(Counter(c["expected"] for c in cases)))
    print("by category:", dict(Counter(c["cat"] for c in cases)))
