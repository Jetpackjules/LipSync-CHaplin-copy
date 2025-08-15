#! /usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
from scipy import ndimage
from scipy.fft import fft2, ifft2, fftshift, ifftshift

class LipEnhancer:
    def __init__(self):
        """Initialize lip enhancement techniques"""
        pass
    
    def apply_frequency_domain_filtering(self, frame, low_cutoff=10, high_cutoff=50):
        """
        Apply frequency domain filtering to enhance lip features
        This helps remove low-frequency noise and enhance high-frequency details
        """
        # Convert to float for FFT
        frame_float = frame.astype(np.float32)
        
        # Apply FFT
        f_transform = fft2(frame_float)
        f_shift = fftshift(f_transform)
        
        # Create frequency mask
        rows, cols = frame.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create bandpass filter
        mask = np.zeros((rows, cols), np.float32)
        y, x = np.ogrid[:rows, :cols]
        mask_area = (x - ccol) ** 2 + (y - crow) ** 2
        mask[mask_area >= low_cutoff ** 2] = 1
        mask[mask_area >= high_cutoff ** 2] = 0
        
        # Apply mask
        f_shift_filtered = f_shift * mask
        
        # Inverse FFT
        f_ishift = ifftshift(f_shift_filtered)
        img_back = ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        # Normalize
        img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
        
        return img_back.astype(np.uint8)
    
    def apply_morphological_operations(self, frame, kernel_size=3):
        """
        Apply morphological operations to enhance lip contours
        """
        # Create kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Apply opening (erosion followed by dilation) to remove noise
        opened = cv2.morphologyEx(frame, cv2.MORPH_OPEN, kernel)
        
        # Apply closing (dilation followed by erosion) to fill gaps
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        return closed
    
    def apply_adaptive_thresholding(self, frame, block_size=11, c=2):
        """
        Apply adaptive thresholding to enhance lip boundaries
        """
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(frame, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, block_size, c)
        
        return thresh
    
    def apply_gabor_filtering(self, frame, ksize=15, sigma=3, theta=0, lambda_=10, gamma=0.5, psi=0):
        """
        Apply Gabor filtering to enhance directional lip features
        """
        # Create Gabor kernel
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambda_, gamma, psi, ktype=cv2.CV_32F)
        
        # Apply Gabor filter
        filtered = cv2.filter2D(frame, cv2.CV_8UC3, kernel)
        
        return filtered
    
    def apply_multi_scale_enhancement(self, frame):
        """
        Apply multi-scale enhancement using different kernel sizes
        """
        # Apply different scales of Gaussian blur
        scales = [1, 2, 4]
        enhanced = np.zeros_like(frame, dtype=np.float32)
        
        for scale in scales:
            # Blur at current scale
            blurred = cv2.GaussianBlur(frame, (0, 0), scale)
            
            # Subtract from original to get high-frequency details
            detail = frame.astype(np.float32) - blurred.astype(np.float32)
            
            # Weight by scale (smaller scales get higher weights)
            weight = 1.0 / scale
            enhanced += detail * weight
        
        # Normalize and convert back to uint8
        enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        
        return enhanced.astype(np.uint8)
    
    def apply_contrast_stretching(self, frame, lower_percentile=5, upper_percentile=95):
        """
        Apply contrast stretching to enhance local contrast
        """
        # Calculate percentiles
        lower_val = np.percentile(frame, lower_percentile)
        upper_val = np.percentile(frame, upper_percentile)
        
        # Stretch contrast
        stretched = np.clip((frame - lower_val) / (upper_val - lower_val) * 255, 0, 255)
        
        return stretched.astype(np.uint8)
    
    def apply_retinex_enhancement(self, frame, sigma=30):
        """
        Apply Retinex algorithm for illumination normalization
        """
        # Convert to float
        frame_float = frame.astype(np.float32)
        
        # Apply Gaussian blur to estimate illumination
        illumination = cv2.GaussianBlur(frame_float, (0, 0), sigma)
        
        # Avoid division by zero
        illumination = np.maximum(illumination, 1)
        
        # Apply Retinex
        reflectance = np.log(frame_float + 1) - np.log(illumination + 1)
        
        # Normalize
        reflectance = cv2.normalize(reflectance, None, 0, 255, cv2.NORM_MINMAX)
        
        return reflectance.astype(np.uint8)
    
    def enhance_lips(self, frame, techniques=None):
        """
        Apply comprehensive lip enhancement pipeline
        
        Args:
            frame: Input grayscale frame
            techniques: List of techniques to apply ['freq', 'morph', 'gabor', 'multi', 'contrast', 'retinex']
        """
        if techniques is None:
            techniques = ['freq', 'morph', 'contrast']
        
        enhanced = frame.copy()
        
        for technique in techniques:
            if technique == 'freq':
                enhanced = self.apply_frequency_domain_filtering(enhanced)
            elif technique == 'morph':
                enhanced = self.apply_morphological_operations(enhanced)
            elif technique == 'gabor':
                enhanced = self.apply_gabor_filtering(enhanced)
            elif technique == 'multi':
                enhanced = self.apply_multi_scale_enhancement(enhanced)
            elif technique == 'contrast':
                enhanced = self.apply_contrast_stretching(enhanced)
            elif technique == 'retinex':
                enhanced = self.apply_retinex_enhancement(enhanced)
        
        return enhanced 