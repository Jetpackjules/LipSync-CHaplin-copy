import cv2
import numpy as np
import mediapipe as mp

class FastFunnyFaceDetector:
    def __init__(self, crop_size=96, margin_ratio=0.2):
        """
        ULTRA-FAST funny face detector for smooth performance!
        
        Args:
            crop_size: Smaller crop size for speed
            margin_ratio: Smaller margin for speed
        """
        self.crop_size = crop_size
        self.margin_ratio = margin_ratio
        self.grayscale_mode = False  # Track grayscale state
        
        # Initialize MediaPipe face mesh with lower quality for speed
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,  # Disable refinement for speed
            min_detection_confidence=0.3,  # Lower confidence for speed
            min_tracking_confidence=0.3
        )
        
        # Reduced landmark sets for speed
        self.left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249]  # Fewer points
        self.right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155]    # Fewer points
        self.mouth_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308]  # Fewer points
        
        # Clean window titles (no emojis for cleaner look)
        self.window_titles = {
            'left_eye': 'Left Eye',
            'right_eye': 'Right Eye', 
            'mouth': 'Mouth'
        }
        
    def detect_face_features_fast(self, frame):
        """Ultra-fast feature detection"""
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (320, 240))
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None, None
            
        face_landmarks = results.multi_face_landmarks[0]
        
        # Scale factor to convert back to original frame size
        scale_x = frame.shape[1] / 320
        scale_y = frame.shape[0] / 240
        
        # Extract landmarks with scaling
        left_eye_landmarks = []
        right_eye_landmarks = []
        mouth_landmarks = []
        
        for idx in self.left_eye_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * 320 * scale_x)
            y = int(landmark.y * 240 * scale_y)
            left_eye_landmarks.append([x, y])
            
        for idx in self.right_eye_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * 320 * scale_x)
            y = int(landmark.y * 240 * scale_y)
            right_eye_landmarks.append([x, y])
            
        for idx in self.mouth_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * 320 * scale_x)
            y = int(landmark.y * 240 * scale_y)
            mouth_landmarks.append([x, y])
            
        return np.array(left_eye_landmarks), np.array(right_eye_landmarks), np.array(mouth_landmarks)
    
    def calculate_feature_bbox_fast(self, landmarks):
        """Fast bounding box calculation"""
        if landmarks is None or len(landmarks) == 0:
            return None
            
        # Simple center and size calculation
        center = np.mean(landmarks, axis=0)
        size = np.max(landmarks, axis=0) - np.min(landmarks, axis=0)
        
        # Smaller margin for speed
        margin = np.max(size) * self.margin_ratio
        crop_size = int(np.max(size) + 2 * margin)
        crop_size = max(crop_size, self.crop_size // 2)
        
        x_min = int(center[0] - crop_size // 2)
        y_min = int(center[1] - crop_size // 2)
        x_max = x_min + crop_size
        y_max = y_min + crop_size
        
        return x_min, y_min, x_max, y_max
    
    def crop_feature_region_fast(self, frame, bbox):
        """Fast cropping with grayscale support"""
        if bbox is None:
            return None
            
        x_min, y_min, x_max, y_max = bbox
        
        h, w = frame.shape[:2]
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)
        
        cropped = frame[y_min:y_max, x_min:x_max]
        cropped = cv2.resize(cropped, (self.crop_size, self.crop_size))
        
        # Convert to grayscale if enabled
        if self.grayscale_mode and len(cropped.shape) == 3:
            cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        
        return cropped
    
    def process_frame_fast(self, frame):
        """Ultra-fast frame processing"""
        left_eye_landmarks, right_eye_landmarks, mouth_landmarks = self.detect_face_features_fast(frame)
        
        features = {}
        
        if left_eye_landmarks is not None:
            bbox = self.calculate_feature_bbox_fast(left_eye_landmarks)
            crop = self.crop_feature_region_fast(frame, bbox)
            if crop is not None:
                features['left_eye'] = crop
        
        if right_eye_landmarks is not None:
            bbox = self.calculate_feature_bbox_fast(right_eye_landmarks)
            crop = self.crop_feature_region_fast(frame, bbox)
            if crop is not None:
                features['right_eye'] = crop
        
        if mouth_landmarks is not None:
            bbox = self.calculate_feature_bbox_fast(mouth_landmarks)
            crop = self.crop_feature_region_fast(frame, bbox)
            if crop is not None:
                features['mouth'] = crop
        
        return features
    
    def run_fast_funny_detector(self):
        """Run the ULTRA-FAST funny face detector"""
        print("⚡ Starting ULTRA-FAST Funny Face Detector! ⚡")
        print("Press 'q' to quit, 's' to save a screenshot, SPACEBAR to toggle grayscale")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open webcam!")
            return
        
        # Set lower resolution for maximum speed
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)  # Set to 30 FPS
        
        # Create windows
        for title in self.window_titles.values():
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 150, 150)  # Smaller windows
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            features = self.process_frame_fast(frame)
            
            # Display features (no borders, clean windows)
            if 'left_eye' in features:
                cv2.imshow(self.window_titles['left_eye'], features['left_eye'])
            
            if 'right_eye' in features:
                cv2.imshow(self.window_titles['right_eye'], features['right_eye'])
            
            if 'mouth' in features:
                cv2.imshow(self.window_titles['mouth'], features['mouth'])
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                frame_count += 1
                filename = f'fast_funny_face_{frame_count}.jpg'
                cv2.imwrite(filename, frame)
                print(f"⚡ Saved screenshot as '{filename}'")
            elif key == ord(' '):  # Spacebar
                self.grayscale_mode = not self.grayscale_mode
                print(f"⚡ Grayscale mode: {'ON' if self.grayscale_mode else 'OFF'}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("⚡ ULTRA-FAST funny face detector closed! ⚡")

if __name__ == "__main__":
    detector = FastFunnyFaceDetector(crop_size=96, margin_ratio=0.2)
    detector.run_fast_funny_detector() 