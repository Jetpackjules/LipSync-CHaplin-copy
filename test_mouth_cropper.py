import cv2
import numpy as np
from pipelines.detectors.mediapipe.mouth_cropper import MouthCropper

def test_mouth_cropper():
    """Test the enhanced mouth cropper"""
    print("Testing Enhanced Mouth Cropper...")
    
    # Initialize mouth cropper
    cropper = MouthCropper(crop_size=128, margin_ratio=0.3, convert_gray=True)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    print("Press 'q' to quit, 's' to save a sample")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process frame with mouth cropper
        mouth_crop, landmarks = cropper.process_frame(frame)
        
        if mouth_crop is not None:
            # Display original frame
            cv2.imshow('Original', cv2.flip(frame, 1))
            
            # Display mouth crop
            cv2.imshow('Mouth Crop', mouth_crop)
            
            # Draw mouth landmarks on original frame if available
            if landmarks is not None:
                for point in landmarks:
                    cv2.circle(frame, (int(point[0]), int(point[1])), 2, (0, 255, 0), -1)
                cv2.imshow('With Landmarks', cv2.flip(frame, 1))
        else:
            # If no mouth detected, show original frame
            cv2.imshow('Original', cv2.flip(frame, 1))
            cv2.imshow('Mouth Crop', np.zeros((128, 128), dtype=np.uint8))
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and mouth_crop is not None:
            # Save sample
            cv2.imwrite('mouth_crop_sample.jpg', mouth_crop)
            print("Saved mouth crop sample as 'mouth_crop_sample.jpg'")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Mouth cropper test completed!")

if __name__ == "__main__":
    test_mouth_cropper() 