#! /usr/bin/env python
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
from .mouth_cropper import MouthCropper


class EnhancedVideoProcess:
    def __init__(self, crop_size=128, margin_ratio=0.3, convert_gray=True, 
                 enable_sharpening=True, enable_noise_reduction=True, 
                 enable_edge_enhancement=True, enable_histogram_eq=True):
        """
        Enhanced video processor with mouth-specific cropping and advanced post-processing
        
        Args:
            crop_size: Size of the cropped mouth region
            margin_ratio: Additional margin around mouth
            convert_gray: Whether to convert to grayscale
            enable_sharpening: Enable unsharp masking
            enable_noise_reduction: Enable bilateral filtering
            enable_edge_enhancement: Enable edge enhancement
            enable_histogram_eq: Enable adaptive histogram equalization
        """
        self.mouth_cropper = MouthCropper(
            crop_size=crop_size,
            margin_ratio=margin_ratio,
            convert_gray=convert_gray
        )
        self.convert_gray = convert_gray
        self.enable_sharpening = enable_sharpening
        self.enable_noise_reduction = enable_noise_reduction
        self.enable_edge_enhancement = enable_edge_enhancement
        self.enable_histogram_eq = enable_histogram_eq
        
    def apply_sharpening(self, frame):
        """Apply unsharp masking for better detail"""
        if not self.enable_sharpening:
            return frame
            
        # Create Gaussian blur
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
        
        # Apply unsharp masking
        sharpened = cv2.addWeighted(frame, 1.5, blurred, -0.5, 0)
        
        return sharpened
    
    def apply_noise_reduction(self, frame):
        """Apply bilateral filtering to reduce noise while preserving edges"""
        if not self.enable_noise_reduction:
            return frame
            
        # Bilateral filter preserves edges while reducing noise
        denoised = cv2.bilateralFilter(frame, 9, 75, 75)
        
        return denoised
    
    def apply_edge_enhancement(self, frame):
        """Enhance edges for better lip contour visibility"""
        if not self.enable_edge_enhancement:
            return frame
            
        # Create edge mask
        edges = cv2.Laplacian(frame, cv2.CV_64F)
        edges = np.uint8(np.absolute(edges))
        
        # Enhance edges
        enhanced = cv2.addWeighted(frame, 1.0, edges, 0.3, 0)
        
        return enhanced
    
    def apply_histogram_equalization(self, frame):
        """Apply adaptive histogram equalization for better contrast"""
        if not self.enable_histogram_eq:
            return frame
            
        # Create CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        equalized = clahe.apply(frame)
        
        return equalized
    
    def apply_advanced_processing(self, frame):
        """Apply all advanced post-processing techniques"""
        processed = frame.copy()
        
        # Apply processing in optimal order
        if self.enable_noise_reduction:
            processed = self.apply_noise_reduction(processed)
            
        if self.enable_sharpening:
            processed = self.apply_sharpening(processed)
            
        if self.enable_edge_enhancement:
            processed = self.apply_edge_enhancement(processed)
            
        if self.enable_histogram_eq:
            processed = self.apply_histogram_equalization(processed)
        
        return processed
        
    def __call__(self, video, landmarks=None):
        """
        Process video frames to extract mouth regions with advanced post-processing
        
        Args:
            video: Video frames as numpy array (T, H, W, C)
            landmarks: Optional face landmarks (not used in enhanced version)
            
        Returns:
            Processed video sequence with mouth crops
        """
        # Use the mouth cropper to process all frames
        mouth_crops, _ = self.mouth_cropper.process_video(video)
        
        if len(mouth_crops) == 0:
            print("WARNING: No mouth crops generated!")
            return None
            
        # Apply advanced post-processing to each crop
        processed_crops = []
        for crop in mouth_crops:
            # Apply advanced processing
            processed_crop = self.apply_advanced_processing(crop)
            processed_crops.append(processed_crop)
        
        # Ensure all crops have the same shape
        target_shape = processed_crops[0].shape
        final_crops = []
        
        for crop in processed_crops:
            if crop.shape != target_shape:
                crop = cv2.resize(crop, (target_shape[1], target_shape[0]))
            final_crops.append(crop)
        
        return np.array(final_crops)
    
    def process_single_frame(self, frame):
        """Process a single frame for real-time preview"""
        mouth_crop, _ = self.mouth_cropper.process_frame(frame)
        if mouth_crop is not None:
            mouth_crop = self.apply_advanced_processing(mouth_crop)
        return mouth_crop 