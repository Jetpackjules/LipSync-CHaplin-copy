import cv2
import numpy as np
import mediapipe as mp

class FunnyFaceDetector:
    def __init__(self, crop_size=128, margin_ratio=0.3):
        """
        Funny face detector that shows floating eyes and mouth!
        
        Args:
            crop_size: Size of the cropped regions
            margin_ratio: Additional margin around features
        """
        self.crop_size = crop_size
        self.margin_ratio = margin_ratio
        
        # Initialize MediaPipe face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices (MediaPipe face mesh)
        # Left eye landmarks
        self.left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        # Right eye landmarks  
        self.right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Mouth landmark indices
        self.mouth_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
        
        # Funny window titles
        self.window_titles = {
            'left_eye': '👁️ Left Eye 👁️',
            'right_eye': '👁️ Right Eye 👁️', 
            'mouth': '👄 Mouth 👄'
        }
        
    def detect_face_features(self, frame):
        """Detect eyes and mouth landmarks - OPTIMIZED VERSION"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None, None
            
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract all landmarks in one pass
        left_eye_landmarks = []
        right_eye_landmarks = []
        mouth_landmarks = []
        
        for idx in self.left_eye_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            left_eye_landmarks.append([x, y])
            
        for idx in self.right_eye_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            right_eye_landmarks.append([x, y])
            
        for idx in self.mouth_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            mouth_landmarks.append([x, y])
            
        return np.array(left_eye_landmarks), np.array(right_eye_landmarks), np.array(mouth_landmarks)
    
    def calculate_feature_bbox(self, landmarks):
        """Calculate bounding box around feature with margin"""
        if landmarks is None or len(landmarks) == 0:
            return None
            
        # Calculate center and size
        center = np.mean(landmarks, axis=0)
        size = np.max(landmarks, axis=0) - np.min(landmarks, axis=0)
        
        # Add margin
        margin = np.max(size) * self.margin_ratio
        crop_size = int(np.max(size) + 2 * margin)
        
        # Ensure minimum size
        crop_size = max(crop_size, self.crop_size // 2)
        
        # Calculate bounding box
        x_min = int(center[0] - crop_size // 2)
        y_min = int(center[1] - crop_size // 2)
        x_max = x_min + crop_size
        y_max = y_min + crop_size
        
        return x_min, y_min, x_max, y_max
    
    def crop_feature_region(self, frame, bbox):
        """Crop a feature region from the frame"""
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
        
        return cropped
    
    def add_funny_border(self, image, color=(0, 255, 0), thickness=3):
        """Add a funny colored border around the image"""
        bordered = cv2.copyMakeBorder(
            image, 
            thickness, thickness, thickness, thickness,
            cv2.BORDER_CONSTANT, 
            value=color
        )
        return bordered
    
    def process_frame(self, frame):
        """Process a single frame to extract all features"""
        # Detect features
        left_eye_landmarks, right_eye_landmarks, mouth_landmarks = self.detect_face_features(frame)
        
        # Process each feature
        features = {}
        
        # Left eye
        if left_eye_landmarks is not None:
            bbox = self.calculate_feature_bbox(left_eye_landmarks)
            left_eye_crop = self.crop_feature_region(frame, bbox)
            if left_eye_crop is not None:
                features['left_eye'] = left_eye_crop
        
        # Right eye
        if right_eye_landmarks is not None:
            bbox = self.calculate_feature_bbox(right_eye_landmarks)
            right_eye_crop = self.crop_feature_region(frame, bbox)
            if right_eye_crop is not None:
                features['right_eye'] = right_eye_crop
        
        # Mouth
        if mouth_landmarks is not None:
            bbox = self.calculate_feature_bbox(mouth_landmarks)
            mouth_crop = self.crop_feature_region(frame, bbox)
            if mouth_crop is not None:
                features['mouth'] = mouth_crop
        
        return features
    
    def run_funny_detector(self):
        """Run the funny face detector with floating windows - OPTIMIZED"""
        print("🎭 Starting Funny Face Detector! 🎭")
        print("Press 'q' to quit, 's' to save a funny screenshot")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open webcam!")
            return
        
        # Set lower resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Create windows
        for title in self.window_titles.values():
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 200, 200)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            features = self.process_frame(frame)
            
            # Display features with funny borders (only if detected)
            if 'left_eye' in features:
                left_eye_with_border = self.add_funny_border(features['left_eye'], (0, 255, 0))  # Green
                cv2.imshow(self.window_titles['left_eye'], left_eye_with_border)
            
            if 'right_eye' in features:
                right_eye_with_border = self.add_funny_border(features['right_eye'], (255, 0, 0))  # Blue
                cv2.imshow(self.window_titles['right_eye'], right_eye_with_border)
            
            if 'mouth' in features:
                mouth_with_border = self.add_funny_border(features['mouth'], (0, 0, 255))  # Red
                cv2.imshow(self.window_titles['mouth'], mouth_with_border)
            
            # Show original frame (simplified - no landmark drawing)
            cv2.imshow('🎭 Original Face 🎭', cv2.flip(frame, 1))
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save funny screenshot
                frame_count += 1
                filename = f'funny_face_{frame_count}.jpg'
                cv2.imwrite(filename, frame)
                print(f"😄 Saved funny screenshot as '{filename}'")
        
        cap.release()
        cv2.destroyAllWindows()
        print("🎭 Funny face detector closed! 🎭")

if __name__ == "__main__":
    detector = FunnyFaceDetector(crop_size=128, margin_ratio=0.3)
    detector.run_funny_detector() 