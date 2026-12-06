import json
import os
import sys
import time

import cv2

from datetime import datetime

from PyQt5.QtCore import (
    Qt,
    QThread,
    QTimer,
    pyqtSignal
)

from PyQt5.QtGui import (
    QImage,
    QPixmap
)

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QTextEdit,
    QMessageBox,
    QLineEdit,
    QComboBox
)

from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas
)

from matplotlib.figure import Figure

from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    IMAGE_DIR,
    BASELINE_IMAGE,
    VLM_INTERVAL_SECONDS,
    YELLOW_INCREASE_ALERT,
    BROWN_INCREASE_ALERT
)

from vision_engine import PlantVisionEngine
from database import PlantDatabase


# =========================================================
# VLM WORKER
# =========================================================

class VLMWorker(QThread):

    finished_signal = pyqtSignal(object)

    def __init__(
        self,
        engine,
        image,
        colors,
        baseline
    ):

        super().__init__()

        self.engine = engine
        self.image = image.copy()
        self.colors = colors
        self.baseline = baseline

    def run(self):

        result = self.engine.analyze_with_vlm(
            self.image,
            self.colors,
            self.baseline
        )

        self.finished_signal.emit(result)


# =========================================================
# CHART
# =========================================================

class ColorChart(FigureCanvas):

    def __init__(self):

        self.figure = Figure(
            figsize=(6, 3),
            tight_layout=True
        )

        self.ax = self.figure.add_subplot(111)

        super().__init__(self.figure)

        self.update_chart([])

    def update_chart(self, history):

        self.ax.clear()

        if history:

            timestamps = [
                row[0][-8:]
                for row in history
            ]

            greens = [
                row[1]
                for row in history
            ]

            yellows = [
                row[2]
                for row in history
            ]

            browns = [
                row[3]
                for row in history
            ]

            self.ax.plot(
                timestamps,
                greens,
                marker="o",
                label="Green"
            )

            self.ax.plot(
                timestamps,
                yellows,
                marker="o",
                label="Yellow"
            )

            self.ax.plot(
                timestamps,
                browns,
                marker="o",
                label="Brown"
            )

            self.ax.tick_params(
                axis="x",
                labelrotation=35,
                labelsize=8
            )

            self.ax.legend()

        else:

            self.ax.text(
                0.5,
                0.5,
                "No historical measurements yet",
                ha="center",
                va="center",
                transform=self.ax.transAxes
            )

        self.ax.set_title(
            "Leaf Color History"
        )

        self.ax.set_ylabel(
            "Percentage (%)"
        )

        self.ax.set_ylim(
            0,
            100
        )

        self.ax.grid(
            True,
            alpha=0.3
        )

        self.draw()


# =========================================================
# MAIN WINDOW
# =========================================================

class PlantMonitor(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "AI Plant Leaf Color Monitoring"
        )

        self.resize(
            1400,
            900
        )

        self.engine = PlantVisionEngine()
        self.database = PlantDatabase()

        self.camera = None

        self.last_frame = None
        self.last_color_result = None
        self.last_baseline_result = None

        self.last_vlm_time = 0

        self.vlm_worker = None

        self.plant_name = "Plant 1"

        self.build_ui()
        self.open_camera()

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self.update_frame
        )

        self.timer.start(33)

    # -----------------------------------------------------
    # User interface
    # -----------------------------------------------------

    def build_ui(self):

        central = QWidget()

        self.setCentralWidget(
            central
        )

        main_layout = QVBoxLayout(
            central
        )

        # Header
        header = QLabel(
            "AI PLANT LEAF COLOR CHANGE MONITOR"
        )

        header.setAlignment(
            Qt.AlignCenter
        )

        header.setStyleSheet("""
            QLabel {
                background-color: #173f2a;
                color: white;
                font-size: 23px;
                font-weight: bold;
                padding: 15px;
                border-radius: 8px;
            }
        """)

        main_layout.addWidget(
            header
        )

        # Plant name
        name_layout = QHBoxLayout()

        name_layout.addWidget(
            QLabel("Plant name:")
        )

        self.plant_input = QLineEdit(
            "Plant 1"
        )

        self.plant_input.setMaximumWidth(
            220
        )

        name_layout.addWidget(
            self.plant_input
        )

        self.load_plant_button = QPushButton(
            "Load Plant History"
        )

        self.load_plant_button.clicked.connect(
            self.load_plant_history
        )

        name_layout.addWidget(
            self.load_plant_button
        )

        name_layout.addStretch()

        main_layout.addLayout(
            name_layout
        )

        # Camera and analysis area
        content_layout = QHBoxLayout()

        # Camera
        camera_group = QGroupBox(
            "Live Camera"
        )

        camera_layout = QVBoxLayout(
            camera_group
        )

        self.camera_label = QLabel(
            "Waiting for camera..."
        )

        self.camera_label.setMinimumSize(
            640,
            360
        )

        self.camera_label.setAlignment(
            Qt.AlignCenter
        )

        self.camera_label.setStyleSheet(
            "background-color: #222; color: white;"
        )

        camera_layout.addWidget(
            self.camera_label
        )

        content_layout.addWidget(
            camera_group,
            2
        )

        # Measurements
        right_layout = QVBoxLayout()

        measurement_group = QGroupBox(
            "OpenCV Color Analysis"
        )

        measurement_layout = QGridLayout(
            measurement_group
        )

        self.green_label = QLabel(
            "Green: --"
        )

        self.yellow_label = QLabel(
            "Yellow: --"
        )

        self.brown_label = QLabel(
            "Brown: --"
        )

        self.other_label = QLabel(
            "Other: --"
        )

        self.status_label = QLabel(
            "Waiting for leaf..."
        )

        self.status_label.setWordWrap(
            True
        )

        self.green_label.setStyleSheet(
            "color: green; font-size: 17px;"
        )

        self.yellow_label.setStyleSheet(
            "color: #b38b00; font-size: 17px;"
        )

        self.brown_label.setStyleSheet(
            "color: brown; font-size: 17px;"
        )

        measurement_layout.addWidget(
            self.green_label,
            0,
            0
        )

        measurement_layout.addWidget(
            self.yellow_label,
            1,
            0
        )

        measurement_layout.addWidget(
            self.brown_label,
            2,
            0
        )

        measurement_layout.addWidget(
            self.other_label,
            3,
            0
        )

        measurement_layout.addWidget(
            self.status_label,
            4,
            0
        )

        right_layout.addWidget(
            measurement_group
        )

        # Buttons
        self.baseline_button = QPushButton(
            "Capture Baseline"
        )

        self.baseline_button.clicked.connect(
            self.capture_baseline
        )

        self.analyze_button = QPushButton(
            "Analyze with VLM"
        )

        self.analyze_button.clicked.connect(
            self.analyze_now
        )

        self.save_button = QPushButton(
            "Save Measurement"
        )

        self.save_button.clicked.connect(
            self.save_current_measurement
        )

        self.export_button = QPushButton(
            "Export CSV"
        )

        self.export_button.clicked.connect(
            self.export_csv
        )

        for button in [
            self.baseline_button,
            self.analyze_button,
            self.save_button,
            self.export_button
        ]:

            button.setMinimumHeight(
                38
            )

            right_layout.addWidget(
                button
            )

        content_layout.addLayout(
            right_layout,
            1
        )

        main_layout.addLayout(
            content_layout
        )

        # Chart
        chart_group = QGroupBox(
            "Historical Color Measurements"
        )

        chart_layout = QVBoxLayout(
            chart_group
        )

        self.chart = ColorChart()

        chart_layout.addWidget(
            self.chart
        )

        main_layout.addWidget(
            chart_group
        )

        # VLM observations
        vlm_group = QGroupBox(
            "VLM Visual Analysis"
        )

        vlm_layout = QVBoxLayout(
            vlm_group
        )

        self.vlm_text = QTextEdit()

        self.vlm_text.setReadOnly(
            True
        )

        self.vlm_text.setPlaceholderText(
            "VLM observations will appear here."
        )

        self.vlm_text.setMaximumHeight(
            150
        )

        vlm_layout.addWidget(
            self.vlm_text
        )

        main_layout.addWidget(
            vlm_group
        )

        self.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 1px solid #888;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
            }

            QPushButton {
                padding: 8px;
            }
        """)

    # -----------------------------------------------------
    # Camera
    # -----------------------------------------------------

    def open_camera(self):

        self.camera = cv2.VideoCapture(
            CAMERA_INDEX
        )

        if not self.camera.isOpened():

            QMessageBox.warning(
                self,
                "Camera Error",
                "Cannot open the camera. "
                "Check the camera index."
            )

            return

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

    def update_frame(self):

        if self.camera is None:
            return

        ret, frame = self.camera.read()

        if not ret:
            return

        # Mirror the image for easier positioning.
        frame = cv2.flip(
            frame,
            1
        )

        self.last_frame = frame.copy()

        result = self.engine.analyze_colors(
            frame
        )

        self.last_color_result = result

        display = frame.copy()

        if result["valid"]:

            colors = result["percentages"]

            self.green_label.setText(
                f"Green: {colors['green']:.2f}%"
            )

            self.yellow_label.setText(
                f"Yellow: {colors['yellow']:.2f}%"
            )

            self.brown_label.setText(
                f"Brown: {colors['brown']:.2f}%"
            )

            self.other_label.setText(
                f"Other: {colors['other']:.2f}%"
            )

            x, y, w, h = result["leaf"]["bbox"]

            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                "Estimated leaf region",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            self.status_label.setText(
                "Leaf region detected"
            )

            current_time = time.time()

            if (
                current_time - self.last_vlm_time
                >= VLM_INTERVAL_SECONDS
                and (
                    self.vlm_worker is None
                    or not self.vlm_worker.isRunning()
                )
            ):

                self.start_vlm_analysis()

        else:

            self.status_label.setText(
                result["message"]
            )

        self.show_camera_image(
            display
        )

    def show_camera_image(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        h, w, channels = rgb.shape

        image = QImage(
            rgb.data,
            w,
            h,
            channels * w,
            QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(
            image
        )

        self.camera_label.setPixmap(
            pixmap.scaled(
                self.camera_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    # -----------------------------------------------------
    # Baseline
    # -----------------------------------------------------

    def capture_baseline(self):

        if self.last_frame is None:

            QMessageBox.warning(
                self,
                "Baseline",
                "No camera image is available."
            )

            return

        result = self.engine.analyze_colors(
            self.last_frame
        )

        if not result["valid"]:

            QMessageBox.warning(
                self,
                "Baseline",
                result["message"]
            )

            return

        success = cv2.imwrite(
            BASELINE_IMAGE,
            self.last_frame
        )

        if not success:

            QMessageBox.warning(
                self,
                "Baseline",
                "Failed to save baseline image."
            )

            return

        QMessageBox.information(
            self,
            "Baseline Saved",
            "Baseline image saved successfully.\n\n"
            "Future measurements can be compared "
            "with this image."
        )

    # -----------------------------------------------------
    # VLM
    # -----------------------------------------------------

    def start_vlm_analysis(self):

        if self.last_frame is None:
            return

        if (
            self.last_color_result is None
            or not self.last_color_result["valid"]
        ):
            return

        if (
            self.vlm_worker is not None
            and self.vlm_worker.isRunning()
        ):
            return

        self.last_vlm_time = time.time()

        baseline = self.engine.compare_baseline(
            self.last_frame
        )

        self.last_baseline_result = baseline

        self.vlm_text.setPlainText(
            "Analyzing image with Ollama VLM..."
        )

        self.vlm_worker = VLMWorker(
            self.engine,
            self.last_frame,
            self.last_color_result,
            baseline
        )

        self.vlm_worker.finished_signal.connect(
            self.on_vlm_finished
        )

        self.vlm_worker.start()

    def analyze_now(self):

        if self.last_frame is None:

            QMessageBox.warning(
                self,
                "VLM",
                "No camera frame available."
            )

            return

        if (
            self.vlm_worker is not None
            and self.vlm_worker.isRunning()
        ):

            QMessageBox.information(
                self,
                "VLM",
                "An analysis is already running."
            )

            return

        self.last_vlm_time = time.time()

        self.start_vlm_analysis()

    def on_vlm_finished(self, result):

        if not result["success"]:

            self.vlm_text.setPlainText(
                result.get(
                    "message",
                    "VLM analysis failed."
                )
            )

            return

        analysis = result["analysis"]

        self.vlm_text.setPlainText(
            json.dumps(
                analysis,
                indent=2,
                ensure_ascii=False
            )
        )

    # -----------------------------------------------------
    # Alerts
    # -----------------------------------------------------

    def get_alert(self, colors, baseline):

        if not baseline.get("available"):

            return "NO_BASELINE"

        changes = baseline["change"]

        alerts = []

        if (
            changes["yellow"]
            >= YELLOW_INCREASE_ALERT
        ):

            alerts.append(
                "Yellow coloration increased"
            )

        if (
            changes["brown"]
            >= BROWN_INCREASE_ALERT
        ):

            alerts.append(
                "Brown coloration increased"
            )

        if alerts:

            return "; ".join(
                alerts
            )

        return "No configured color-change alert"

    # -----------------------------------------------------
    # Save measurement
    # -----------------------------------------------------

    def save_current_measurement(self):

        if (
            self.last_frame is None
            or self.last_color_result is None
            or not self.last_color_result["valid"]
        ):

            QMessageBox.warning(
                self,
                "Save",
                "No valid leaf measurement is available."
            )

            return

        colors = self.last_color_result["percentages"]

        baseline = self.engine.compare_baseline(
            self.last_frame
        )

        alert = self.get_alert(
            colors,
            baseline
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        image_path = os.path.join(
            IMAGE_DIR,
            f"leaf_{timestamp}.jpg"
        )

        if not cv2.imwrite(
            image_path,
            self.last_frame
        ):

            QMessageBox.warning(
                self,
                "Save",
                "Failed to save image."
            )

            return

        observations = self.vlm_text.toPlainText()

        plant_name = (
            self.plant_input.text().strip()
            or "Plant 1"
        )

        try:

            self.database.save_measurement(
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                plant_name,
                colors,
                alert,
                image_path,
                observations
            )

            self.refresh_chart()

            QMessageBox.information(
                self,
                "Saved",
                f"Measurement saved successfully.\n\n"
                f"Plant: {plant_name}\n"
                f"Green: {colors['green']:.2f}%\n"
                f"Yellow: {colors['yellow']:.2f}%\n"
                f"Brown: {colors['brown']:.2f}%\n"
                f"Alert: {alert}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Database Error",
                str(error)
            )

    # -----------------------------------------------------
    # History
    # -----------------------------------------------------

    def load_plant_history(self):

        self.plant_name = (
            self.plant_input.text().strip()
            or "Plant 1"
        )

        self.refresh_chart()

    def refresh_chart(self):

        plant_name = (
            self.plant_input.text().strip()
            or "Plant 1"
        )

        history = self.database.get_history(
            plant_name
        )

        self.chart.update_chart(
            history
        )

    # -----------------------------------------------------
    # CSV export
    # -----------------------------------------------------

    def export_csv(self):

        try:

            path = self.database.export_csv()

            QMessageBox.information(
                self,
                "CSV Export",
                f"CSV report saved to:\n{path}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Export Error",
                str(error)
            )

    # -----------------------------------------------------
    # Cleanup
    # -----------------------------------------------------

    def closeEvent(self, event):

        self.timer.stop()

        if self.camera is not None:
            self.camera.release()

        if (
            self.vlm_worker is not None
            and self.vlm_worker.isRunning()
        ):

            self.vlm_worker.wait(
                20000
            )

        event.accept()


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================

def main():

    app = QApplication(
        sys.argv
    )

    window = PlantMonitor()

    window.show()

    sys.exit(
        app.exec_()
    )


if __name__ == "__main__":
    main()