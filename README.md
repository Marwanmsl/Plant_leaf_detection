# 🌱 AI-Based Plant Leaf Color Change Monitoring System

## Project Overview

An AI-powered plant health monitoring application developed using Python, OpenCV, PyQt5, and Vision Language Models (VLMs). The system combines traditional computer vision techniques with multimodal AI to monitor plant leaf color variations, analyze visual changes, and track potential indicators of plant stress over time.

The application captures live camera footage, identifies leaf regions, calculates the percentage distribution of green, yellow, and brown colors, and compares current measurements against a reference baseline image.

Additionally, an Ollama-powered Vision Language Model analyzes leaf images and provides contextual visual observations to support plant health monitoring.

## 🚀 Key Features

### 1. Real-Time Leaf Detection and Color Analysis
- Captures live video using OpenCV.
- Identifies leaf regions using the custom `PlantVisionEngine`.
- Extracts leaf color information.
- Calculates the percentage distribution of green, yellow, brown, and other colors.
- Displays detected leaf regions with bounding boxes.

### 2. AI-Based Visual Analysis Using VLM
- Integrates an Ollama-based Vision Language Model.
- Analyzes leaf images and color measurements.
- Provides contextual visual observations.
- Compares current leaf conditions with baseline measurements.
- Supports automatic periodic analysis and manual analysis.

### 3. Baseline Image Comparison
- Captures an initial reference image of a plant.
- Stores the baseline for future comparisons.
- Monitors changes in leaf color distribution.
- Identifies increases in yellow and brown coloration.
- Generates configurable alerts based on color changes.

### 4. Historical Plant Monitoring
- Maintains plant-specific measurement records.
- Stores timestamps, color percentages, image paths, alerts, and VLM observations.
- Uses SQLite database integration for persistent data storage.
- Allows users to load historical measurements for individual plants.

### 5. Data Visualization
- Generates historical color measurement charts using Matplotlib.
- Tracks green, yellow, and brown color percentages.
- Visualizes changes over time.
- Helps identify trends in plant leaf coloration.

### 6. Measurement and Report Export
- Saves individual plant measurements.
- Captures and stores corresponding leaf images.
- Exports measurement records into CSV format.
- Maintains historical data for further analysis.

### 7. Desktop Monitoring Interface
- Developed using PyQt5.
- Live camera visualization.
- Real-time color percentage dashboard.
- Interactive baseline capture.
- Manual VLM analysis.
- Historical charts and database access.
- Plant-specific monitoring.

## 🧠 System Architecture

The application follows a modular architecture:

```text
Live Camera
     |
     v
OpenCV Video Capture
     |
     v
Plant Vision Engine
     |
     +-------------------------+
     |                         |
     v                         v
Leaf Detection          Color Analysis
     |                         |
     |                         v
     |                  Color Percentages
     |                         |
     +------------+------------+
                  |
                  v
          Baseline Comparison
                  |
                  v
           Alert Generation
                  |
                  v
          Ollama Vision Model
                  |
                  v
          Visual Observations
                  |
                  v
          SQLite Database
                  |
          +-------+-------+
          |               |
          v               v
    Matplotlib       CSV Export
    Visualization
```

## 🛠️ Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Core application development |
| OpenCV | Image processing and camera integration |
| PyQt5 | Desktop GUI development |
| Ollama | Local VLM inference |
| Vision Language Models | Visual plant condition analysis |
| NumPy | Numerical and image processing |
| Matplotlib | Historical data visualization |
| SQLite | Measurement storage |
| JSON | Structured AI observation display |

## 📂 Project Structure

```text
plant_monitor/
│
├── main.py
│
├── config.py
│
├── vision_engine.py
│
├── database.py
│
├── database/
│
├── images/
│
├── baseline/
│
└── README.md
```

## ⚙️ Main Monitoring Parameters

The system supports configurable parameters for:

- Camera index and resolution.
- VLM analysis interval.
- Yellow coloration increase threshold.
- Brown coloration increase threshold.
- Baseline image location.
- Plant image storage directory.

## 🌍 Potential Applications

- Smart agriculture.
- Plant health monitoring.
- Greenhouse monitoring.
- Early identification of visual stress indicators.
- Agricultural research.
- IoT-based precision agriculture.
- AI-powered plant monitoring systems.

## 🔬 Development Highlights

- Integrated traditional computer vision with multimodal AI.
- Developed a real-time image analysis pipeline.
- Implemented asynchronous VLM processing using PyQt5 worker threads.
- Designed plant-specific historical data management.
- Implemented baseline-based color change monitoring.
- Developed configurable alert generation and data visualization.

## ⚠️ Disclaimer

This system monitors visual leaf color variations and provides AI-generated observations. Color changes alone cannot establish a definitive plant disease or nutrient deficiency diagnosis. Environmental conditions, lighting, camera calibration, and plant species can influence measurements.

## 👨‍💻 Project Focus

**Artificial Intelligence | Computer Vision | Vision Language Models | Smart Agriculture | Python | Real-Time Image Processing**
```

### Suggested GitHub repository details

**Repository name:**
`AI-Plant-Leaf-Monitoring`

**Short description:**

> AI-powered plant health monitoring using OpenCV, real-time leaf color analysis, baseline comparison, and Ollama Vision Language Models with historical tracking and visualization.

**Suggested GitHub topics:**

`computer-vision` `deep-learning` `opencv` `plant-monitoring` `smart-agriculture` `ollama` `vision-language-model` `python` `pyqt5` `precision-agriculture`

**My recommendation:** Highlight this project as an integration of traditional computer vision and local multimodal AI. The combination of quantitative color measurements, baseline comparison, and VLM-generated observations makes it more interesting than a basic plant disease classification application.
