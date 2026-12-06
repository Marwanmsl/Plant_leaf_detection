import base64
import json
import os
import re

import cv2
import numpy as np
import requests

from config import (
    OLLAMA_URL,
    OLLAMA_MODEL,
    BASELINE_IMAGE,
    MIN_LEAF_PIXELS
)


class PlantVisionEngine:

    def __init__(self):
        self.ollama_url = OLLAMA_URL.rstrip("/")
        self.model = OLLAMA_MODEL

        # HSV color ranges.
        self.color_ranges = {
            "green": [
                (
                    np.array([30, 30, 25]),
                    np.array([95, 255, 255])
                )
            ],
            "yellow": [
                (
                    np.array([15, 40, 40]),
                    np.array([35, 255, 255])
                )
            ],
            "brown": [
                (
                    np.array([5, 35, 20]),
                    np.array([25, 255, 200])
                )
            ]
        }

    # -----------------------------------------------------
    # Image encoding
    # -----------------------------------------------------

    @staticmethod
    def encode_image(image):

        success, buffer = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if not success:
            raise ValueError("Unable to encode image.")

        return base64.b64encode(
            buffer.tobytes()
        ).decode("utf-8")

    # -----------------------------------------------------
    # JSON parsing
    # -----------------------------------------------------

    @staticmethod
    def parse_vlm_json(response_text):
        """
        Parse a VLM response safely.

        Supports:
        1. Standard JSON.
        2. JSON wrapped in Markdown code fences.
        3. JSON nested inside an outer observations field.
        4. JSON preceded or followed by explanatory text.
        """

        defaults = {
            "leaf_visibility": "unclear",
            "observations": "Unable to analyze the image.",
            "color_assessment": "Not available",
            "change_assessment": "Not available",
            "possible_causes": [],
            "recommendation": "Capture another clear image.",
            "confidence": "low"
        }

        if isinstance(response_text, dict):
            candidate = response_text

        elif isinstance(response_text, str) and response_text.strip():

            cleaned = response_text.strip()

            # Remove Markdown code fences.
            cleaned = re.sub(
                r"^\s*```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE
            )

            cleaned = re.sub(
                r"\s*```\s*$",
                "",
                cleaned
            )

            try:
                candidate = json.loads(cleaned)

            except json.JSONDecodeError:

                # Attempt to extract a JSON object.
                decoder = json.JSONDecoder()
                candidate = None

                for index, character in enumerate(cleaned):

                    if character != "{":
                        continue

                    try:
                        parsed, _ = decoder.raw_decode(
                            cleaned[index:]
                        )

                        if isinstance(parsed, dict):
                            candidate = parsed
                            break

                    except json.JSONDecodeError:
                        continue

                if candidate is None:
                    return defaults

        else:
            return defaults

        # Handle a response like:
        # {
        #   "observations": "```json { ... } ```",
        #   "color_assessment": "Unstructured response"
        # }
        #
        # The nested structured response is more useful than
        # the outer fallback fields.
        if isinstance(candidate, dict):

            nested = candidate.get("observations")

            if isinstance(nested, str):

                nested_text = nested.strip()

                nested_text = re.sub(
                    r"^\s*```(?:json)?\s*",
                    "",
                    nested_text,
                    flags=re.IGNORECASE
                )

                nested_text = re.sub(
                    r"\s*```\s*$",
                    "",
                    nested_text
                )

                try:
                    nested_data = json.loads(nested_text)

                    if (
                        isinstance(nested_data, dict)
                        and "leaf_visibility" in nested_data
                    ):
                        candidate = nested_data

                except json.JSONDecodeError:
                    pass

        if not isinstance(candidate, dict):
            return defaults

        result = defaults.copy()

        # Copy only recognized fields.
        for key in defaults:

            if key in candidate:
                result[key] = candidate[key]

        # Validate important fields.
        if not isinstance(result["possible_causes"], list):
            result["possible_causes"] = []

        for key in [
            "leaf_visibility",
            "observations",
            "color_assessment",
            "change_assessment",
            "recommendation",
            "confidence"
        ]:
            if not isinstance(result[key], str):
                result[key] = defaults[key]

        # If no meaningful result was parsed, do not report success.
        if (
            result["observations"] == defaults["observations"]
            and "leaf_visibility" not in candidate
        ):
            return defaults

        return result

    # -----------------------------------------------------
    # Leaf segmentation
    # -----------------------------------------------------

    def segment_leaf(self, image):

        if image is None or image.size == 0:
            return None, None

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        combined_mask = np.zeros(
            image.shape[:2],
            dtype=np.uint8
        )

        # Generate a mask for green, yellow and brown regions.
        for ranges in self.color_ranges.values():

            for lower, upper in ranges:

                mask = cv2.inRange(
                    hsv,
                    lower,
                    upper
                )

                combined_mask = cv2.bitwise_or(
                    combined_mask,
                    mask
                )

        kernel = np.ones(
            (5, 5),
            dtype=np.uint8
        )

        combined_mask = cv2.morphologyEx(
            combined_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        combined_mask = cv2.morphologyEx(
            combined_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            combined_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None, combined_mask

        # Filter tiny regions before selecting the largest contour.
        valid_contours = [
            contour
            for contour in contours
            if cv2.contourArea(contour) >= MIN_LEAF_PIXELS
        ]

        if not valid_contours:
            return None, combined_mask

        largest_contour = max(
            valid_contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(largest_contour)

        x, y, w, h = cv2.boundingRect(
            largest_contour
        )

        # Reject extremely small or narrow candidate regions.
        if w < 10 or h < 10:
            return None, combined_mask

        leaf_mask = np.zeros_like(
            combined_mask
        )

        cv2.drawContours(
            leaf_mask,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        crop = image[
            y:y + h,
            x:x + w
        ]

        crop_mask = leaf_mask[
            y:y + h,
            x:x + w
        ]

        segmented = {
            "crop": crop,
            "mask": crop_mask,
            "bbox": (x, y, w, h),
            "area": int(area)
        }

        return segmented, leaf_mask

    # -----------------------------------------------------
    # Color analysis
    # -----------------------------------------------------

    def analyze_colors(self, image):

        segmented, full_mask = self.segment_leaf(
            image
        )

        if segmented is None:

            return {
                "valid": False,
                "message": (
                    "No suitable colored region was detected. "
                    "Place the leaf against a contrasting "
                    "background and improve the lighting."
                ),
                "mask": full_mask
            }

        hsv = cv2.cvtColor(
            segmented["crop"],
            cv2.COLOR_BGR2HSV
        )

        leaf_mask = segmented["mask"] > 0

        total_pixels = int(
            np.count_nonzero(leaf_mask)
        )

        if total_pixels == 0:

            return {
                "valid": False,
                "message": "Empty segmentation mask.",
                "mask": full_mask
            }

        percentages = {}

        for color_name, ranges in self.color_ranges.items():

            color_mask = np.zeros(
                hsv.shape[:2],
                dtype=np.uint8
            )

            for lower, upper in ranges:

                current_mask = cv2.inRange(
                    hsv,
                    lower,
                    upper
                )

                color_mask = cv2.bitwise_or(
                    color_mask,
                    current_mask
                )

            color_pixels = np.count_nonzero(
                (color_mask > 0) & leaf_mask
            )

            percentages[color_name] = round(
                100.0 * color_pixels / total_pixels,
                2
            )

        # HSV ranges can overlap. Count pixels in exclusive categories
        # to ensure the percentages do not exceed 100%.
        green_mask = cv2.inRange(
            hsv,
            *self.color_ranges["green"][0]
        ) > 0

        yellow_mask = cv2.inRange(
            hsv,
            *self.color_ranges["yellow"][0]
        ) > 0

        brown_mask = cv2.inRange(
            hsv,
            *self.color_ranges["brown"][0]
        ) > 0

        green_pixels = green_mask & leaf_mask

        yellow_pixels = (
            yellow_mask
            & leaf_mask
            & ~green_pixels
        )

        brown_pixels = (
            brown_mask
            & leaf_mask
            & ~green_pixels
            & ~yellow_pixels
        )

        other_pixels = (
            leaf_mask
            & ~green_pixels
            & ~yellow_pixels
            & ~brown_pixels
        )

        percentages = {
            "green": round(
                100.0 * np.count_nonzero(green_pixels)
                / total_pixels,
                2
            ),
            "yellow": round(
                100.0 * np.count_nonzero(yellow_pixels)
                / total_pixels,
                2
            ),
            "brown": round(
                100.0 * np.count_nonzero(brown_pixels)
                / total_pixels,
                2
            ),
            "other": round(
                100.0 * np.count_nonzero(other_pixels)
                / total_pixels,
                2
            )
        }

        return {
            "valid": True,
            "percentages": percentages,
            "leaf_area_pixels": total_pixels,
            "leaf": segmented,
            "mask": full_mask
        }

    # -----------------------------------------------------
    # Baseline comparison
    # -----------------------------------------------------

    def compare_baseline(self, current_image):

        if not os.path.exists(BASELINE_IMAGE):

            return {
                "available": False,
                "message": (
                    "No baseline image. Capture a baseline "
                    "when the leaf is in its initial state."
                )
            }

        baseline = cv2.imread(
            BASELINE_IMAGE
        )

        if baseline is None:

            return {
                "available": False,
                "message": "Could not read the baseline image."
            }

        current = cv2.resize(
            current_image,
            (640, 480)
        )

        baseline = cv2.resize(
            baseline,
            (640, 480)
        )

        current_result = self.analyze_colors(
            current
        )

        baseline_result = self.analyze_colors(
            baseline
        )

        if not current_result["valid"]:

            return {
                "available": False,
                "message": (
                    "The current leaf could not be segmented."
                )
            }

        if not baseline_result["valid"]:

            return {
                "available": False,
                "message": (
                    "The baseline leaf could not be segmented."
                )
            }

        current_colors = current_result["percentages"]
        baseline_colors = baseline_result["percentages"]

        changes = {}

        for color in [
            "green",
            "yellow",
            "brown",
            "other"
        ]:

            changes[color] = round(
                current_colors[color] - baseline_colors[color],
                2
            )

        return {
            "available": True,
            "baseline": baseline_colors,
            "current": current_colors,
            "change": changes
        }

    # -----------------------------------------------------
    # VLM analysis
    # -----------------------------------------------------

    def analyze_with_vlm(
        self,
        image,
        color_results,
        baseline_results=None
    ):

        # Do not send an invalid segmentation to the VLM as if it
        # were a verified leaf.
        if not color_results.get("valid"):

            return {
                "success": False,
                "message": (
                    color_results.get("message")
                    or "A suitable leaf region was not detected."
                ),
                "analysis": {
                    "leaf_visibility": "unclear",
                    "observations": (
                        "OpenCV could not identify a suitable "
                        "leaf-colored region."
                    ),
                    "color_assessment": "Not available",
                    "change_assessment": "Not available",
                    "possible_causes": [],
                    "recommendation": (
                        "Capture a clear image of the leaf "
                        "against a contrasting background."
                    ),
                    "confidence": "low"
                }
            }

        segmented = color_results["leaf"]

        leaf_image = segmented["crop"]

        # Keep the segmentation mask aligned with the leaf crop.
        leaf_mask = segmented["mask"]

        # Make the background outside the detected region white.
        # This helps prevent unrelated background objects from
        # distracting the VLM.
        leaf_image = leaf_image.copy()

        leaf_image[leaf_mask == 0] = (255, 255, 255)

        h, w = leaf_image.shape[:2]

        scale = min(
            1.0,
            768 / max(h, w)
        )

        if scale < 1.0:

            leaf_image = cv2.resize(
                leaf_image,
                (
                    max(1, int(w * scale)),
                    max(1, int(h * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

        image_base64 = self.encode_image(
            leaf_image
        )

        percentages = color_results["percentages"]

        prompt = f"""
You are a visual plant leaf monitoring assistant.

The supplied image is a cropped candidate plant region.
The surrounding area may have been replaced with a white
background by computer vision. Do not interpret that white
background as leaf discoloration.

Your first task is to determine whether an actual plant leaf
is visible. A colored object alone is not sufficient evidence
that it is a leaf.

If a plant leaf cannot be identified reliably:
- Set leaf_visibility to "unclear".
- Explain that a reliable leaf assessment cannot be made.
- Do not invent leaf damage, disease, or color changes.

OpenCV estimated these color percentages inside its candidate
region:
Green: {percentages["green"]}%
Yellow: {percentages["yellow"]}%
Brown: {percentages["brown"]}%
Other colors: {percentages["other"]}%

These values are approximate pixel measurements. They are
not a diagnosis and may be incorrect if the segmented object
is not actually a leaf.

Baseline comparison:
{json.dumps(baseline_results or {}, ensure_ascii=False)}

Tasks:
1. Describe only visual features supported by the image.
2. Assess the visible leaf coloration if a leaf is identifiable.
3. Describe visible spots, discoloration or damaged edges.
4. Compare measurements with the baseline only if available.
5. Mention possible causes as possibilities, not diagnoses.
6. Never claim a disease is confirmed.
7. If the image does not clearly show a leaf, say so.

Return ONLY a valid JSON object. Do not include Markdown,
code fences, or text outside the JSON.

Use exactly these fields:
{{
    "leaf_visibility": "clear, partial, or unclear",
    "observations": "description of visible evidence",
    "color_assessment": "description of leaf coloration",
    "change_assessment": "comparison with baseline or unavailable",
    "possible_causes": [],
    "recommendation": "recommended next step",
    "confidence": "low, medium, or high"
}}
"""

        try:

            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "format": "json",
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [image_base64]
                        }
                    ],
                    "options": {
                        "temperature": 0.1
                    }
                },
                timeout=180
            )

            response.raise_for_status()

            data = response.json()

            content = data.get(
                "message", {}
            ).get(
                "content", ""
            )

            if not content.strip():

                return {
                    "success": False,
                    "message": (
                        "Ollama returned an empty response."
                    )
                }

            # IMPORTANT:
            # Use the parser instead of json.loads(content) directly.
            parsed = self.parse_vlm_json(
                content
            )

            # If parsing failed, do not pretend the VLM succeeded.
            if (
                parsed["observations"]
                == "Unable to analyze the image."
            ):

                return {
                    "success": False,
                    "message": (
                        "Could not parse the VLM JSON response."
                    ),
                    "raw_response": content
                }

            return {
                "success": True,
                "analysis": parsed
            }

        except requests.RequestException as error:

            return {
                "success": False,
                "message": (
                    "Ollama request failed: " + str(error)
                )
            }

        except (KeyError, ValueError, TypeError) as error:

            return {
                "success": False,
                "message": (
                    "Could not process Ollama response: "
                    + str(error)
                )
            }
