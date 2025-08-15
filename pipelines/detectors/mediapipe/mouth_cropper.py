#! /usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import mediapipe as mp
from skimage import transform as tf


class MouthCropper:
    def __init__(self, crop_size=128, margin_ratio=0.3, convert_gray=True):
        """
        Initialize mouth cropper for enhanced lip reading
        
        Args:
            crop_size: Size of the cropped mouth region (square)
            margin_ratio: Additional margin around mouth as ratio of mouth size
            convert_gray: Whether to convert to grayscale
        """
        self.crop_size = crop_size
        self.margin_ratio = margin_ratio
        self.convert_gray = convert_gray
        
        # Initialize MediaPipe face mesh for precise mouth landmark detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Mouth landmark indices (MediaPipe face mesh)
        # Outer lip landmarks (0-17)
        self.outer_lip_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
        # Inner lip landmarks (18-35)
        self.inner_lip_indices = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        
    def detect_mouth_landmarks(self, frame):
        """Detect mouth landmarks using MediaPipe face mesh"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
            
        # Get the first face
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract mouth landmarks
        mouth_landmarks = []
        for idx in self.outer_lip_indices + self.inner_lip_indices:
            landmark = face_landmarks.landmark[idx]
            # Convert to pixel coordinates
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            mouth_landmarks.append([x, y])
            
        return np.array(mouth_landmarks)
    
    def calculate_mouth_bbox(self, mouth_landmarks):
        """Calculate bounding box around mouth with margin"""
        if mouth_landmarks is None or len(mouth_landmarks) == 0:
            return None
            
        # Calculate mouth center and size
        mouth_center = np.mean(mouth_landmarks, axis=0)
        mouth_size = np.max(mouth_landmarks, axis=0) - np.min(mouth_landmarks, axis=0)
        
        # Add margin
        margin = np.max(mouth_size) * self.margin_ratio
        crop_size = int(np.max(mouth_size) + 2 * margin)
        
        # Ensure minimum size
        crop_size = max(crop_size, self.crop_size // 2)
        
        # Calculate bounding box
        x_min = int(mouth_center[0] - crop_size // 2)
        y_min = int(mouth_center[1] - crop_size // 2)
        x_max = x_min + crop_size
        y_max = y_min + crop_size
        
        return x_min, y_min, x_max, y_max
    
    def crop_mouth_region(self, frame, bbox):
        """Crop the mouth region from the frame"""
        if bbox is None:
            return None
            
        x_min, y_min, x_max, y_max = bbox
        
        # Ensure coordinates are within frame bounds
        h, w = frame.shape[:2]
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)
        
        # Crop the region
        cropped = frame[y_min:y_max, x_min:x_max]
        
        # Resize to target size
        cropped = cv2.resize(cropped, (self.crop_size, self.crop_size))
        
        # Convert to grayscale if requested
        if self.convert_gray and len(cropped.shape) == 3:
            cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            
        return cropped
    
    def process_frame(self, frame):
        """Process a single frame to extract mouth region"""
        # Detect mouth landmarks
        mouth_landmarks = self.detect_mouth_landmarks(frame)
        
        if mouth_landmarks is None:
            # Fallback: use center of frame
            h, w = frame.shape[:2]
            center_x, center_y = w // 2, h // 2
            crop_size = self.crop_size
            x_min = max(0, center_x - crop_size // 2)
            y_min = max(0, center_y - crop_size // 2)
            x_max = min(w, x_min + crop_size)
            y_max = min(h, y_min + crop_size)
            bbox = (x_min, y_min, x_max, y_max)
        else:
            # Calculate bounding box
            bbox = self.calculate_mouth_bbox(mouth_landmarks)
        
        # Crop mouth region
        mouth_crop = self.crop_mouth_region(frame, bbox)
        
        return mouth_crop, mouth_landmarks
    
    def process_video(self, video_frames):
        """Process a sequence of video frames"""
        mouth_crops = []
        landmarks_list = []
        
        for frame in video_frames:
            mouth_crop, landmarks = self.process_frame(frame)
            if mouth_crop is not None:
                mouth_crops.append(mouth_crop)
                landmarks_list.append(landmarks)
            else:
                # If detection fails, use previous frame's crop or center crop
                if mouth_crops:
                    mouth_crops.append(mouth_crops[-1])
                    landmarks_list.append(landmarks_list[-1])
                else:
                    # First frame failed - create center crop
                    h, w = frame.shape[:2]
                    center_crop = frame[h//2-64:h//2+64, w//2-64:w//2+64]
                    if center_crop.shape[:2] == (128, 128):
                        center_crop = cv2.resize(center_crop, (self.crop_size, self.crop_size))
                        if self.convert_gray and len(center_crop.shape) == 3:
                            center_crop = cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY)
                        mouth_crops.append(center_crop)
                        landmarks_list.append(None)
        
        return np.array(mouth_crops), landmarks_list
    
    def __call__(self, video_frames):
        """Main interface - process video frames"""
        return self.process_video(video_frames) 