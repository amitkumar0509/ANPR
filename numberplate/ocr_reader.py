"""
OCR Reader Module for Automatic Number Plate Recognition (ANPR)

This module handles the extraction of text from cropped number plate images.
It includes preprocessing and multiple OCR engine options.
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path


class PlateOCRReader:
    """
    Main OCR reader class for extracting text from number plate images.
    
    Supports multiple OCR backends and includes preprocessing options.
    """

    def __init__(self, method: str = "rapidocr"):
        """
        Initialize the OCR reader.
        
        Args:
            method: OCR engine to use. Options: 'rapidocr', 'easyocr', 'tesseract'
        """
        self.method = method
        self.reader = None
        self._initialize_reader()

    def _initialize_reader(self) -> None:
        """Initialize the selected OCR engine."""
        if self.method == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR
                self.reader = RapidOCR()
                print("✓ RapidOCR initialized successfully")
            except ImportError:
                print("⚠ RapidOCR not found. Install: pip install rapidocr-onnxruntime")
                raise
        elif self.method == "easyocr":
            try:
                import easyocr
                self.reader = easyocr.Reader(["en"], gpu=False)
                print("✓ EasyOCR initialized successfully")
            except ImportError:
                print("⚠ EasyOCR not found. Install: pip install easyocr")
                raise
        elif self.method == "tesseract":
            try:
                import pytesseract
                self.reader = pytesseract
                print("✓ Tesseract initialized successfully")
            except ImportError:
                print("⚠ Tesseract not found. Install: pip install pytesseract")
                raise
        else:
            raise ValueError(f"Unknown OCR method: {self.method}")

    def preprocess_plate(self, plate_image: np.ndarray) -> np.ndarray:
        """
        Preprocess the plate image to improve OCR accuracy.
        
        Steps:
        1. Convert to grayscale
        2. Apply bilateral filtering for noise reduction
        3. Apply thresholding for better contrast
        
        Args:
            plate_image: Input plate image (BGR format from OpenCV)
            
        Returns:
            Preprocessed image ready for OCR
        """
        # Convert BGR to grayscale
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

        # Apply bilateral filtering to reduce noise while keeping edges sharp
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # Apply adaptive thresholding for better contrast
        # This works better than fixed threshold for varying lighting conditions
        processed = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        return processed

    def read_text_rapidocr(self, image: np.ndarray) -> str:
        """Extract text using RapidOCR engine."""
        if self.reader is None:
            raise RuntimeError("RapidOCR reader not initialized")

        result, _ = self.reader(image)
        if not result:
            return ""

        # Extract text from each detected region
        parts = []
        for item in result:
            if len(item) >= 2:
                text = str(item[1]).strip()
                confidence = float(item[2]) if len(item) >= 3 else 0.0
                # Only keep text with reasonable confidence
                if confidence > 0.3:
                    parts.append(text)

        return " ".join(parts)

    def read_text_easyocr(self, image: np.ndarray) -> str:
        """Extract text using EasyOCR engine."""
        if self.reader is None:
            raise RuntimeError("EasyOCR reader not initialized")

        result = self.reader.readtext(image)
        if not result:
            return ""

        # Extract text from each detected region
        parts = [str(item[1]).strip() for item in result if item[1].strip()]
        return " ".join(parts)

    def read_text_tesseract(self, image: np.ndarray) -> str:
        """Extract text using Tesseract OCR engine."""
        if self.reader is None:
            raise RuntimeError("Tesseract reader not initialized")

        # Use Tesseract with specific configuration for license plates
        # --psm 7: Treat as single text line
        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        text = self.reader.image_to_string(image, config=config)
        return text.strip()

    def read_plate_text(self, plate_image: np.ndarray, preprocess: bool = True) -> str:
        """
        Read text from a number plate image.
        
        Args:
            plate_image: Cropped plate image (BGR format)
            preprocess: Whether to apply preprocessing (recommended: True)
            
        Returns:
            Extracted plate text
        """
        try:
            # Preprocess if requested
            if preprocess:
                image_for_ocr = self.preprocess_plate(plate_image)
            else:
                image_for_ocr = plate_image

            # Use appropriate OCR method
            if self.method == "rapidocr":
                text = self.read_text_rapidocr(image_for_ocr)
            elif self.method == "easyocr":
                text = self.read_text_easyocr(image_for_ocr)
            elif self.method == "tesseract":
                text = self.read_text_tesseract(image_for_ocr)
            else:
                text = ""

            return text

        except Exception as e:
            print(f"⚠ OCR error: {e}")
            return ""

    def clean_plate_text(self, text: str) -> str:
        """
        Clean and normalize OCR output to plate format.
        
        Removes common OCR errors and extra whitespace.
        
        Args:
            text: Raw OCR output
            
        Returns:
            Cleaned plate text
        """
        # Remove extra whitespace
        text = " ".join(text.split())

        # Remove common OCR errors
        text = text.replace("0", "O")  # O-zero confusion
        text = text.replace("1", "I")  # I-one confusion
        text = text.replace("l", "1")  # lowercase L to one
        text = text.upper()  # Ensure uppercase

        return text.strip()
