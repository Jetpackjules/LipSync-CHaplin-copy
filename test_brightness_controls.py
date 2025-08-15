import cv2
import numpy as np

def test_brightness_controls():
    """Test the brightness and contrast controls"""
    print("Testing Brightness and Contrast Controls...")
    print("Adjust the sliders in the 'Brightness Control' window")
    print("Press 'q' to quit")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize brightness control window
    cv2.namedWindow("Brightness Control", cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar('Brightness', "Brightness Control", 50, 100, lambda x: None)
    cv2.createTrackbar('Contrast', "Brightness Control", 50, 100, lambda x: None)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get current slider values
        brightness = cv2.getTrackbarPos('Brightness', "Brightness Control")
        contrast = cv2.getTrackbarPos('Contrast', "Brightness Control")
        
        # Apply adjustments
        adjusted_frame = adjust_frame(frame, brightness, contrast)
        
        # Display original and adjusted frames
        cv2.imshow('Original', cv2.flip(frame, 1))
        cv2.imshow('Adjusted', cv2.flip(adjusted_frame, 1))
        
        # Show current values
        info_frame = np.zeros((100, 300, 3), dtype=np.uint8)
        cv2.putText(info_frame, f"Brightness: {brightness}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(info_frame, f"Contrast: {contrast}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Info', info_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Brightness control test completed!")

def adjust_frame(frame, brightness, contrast):
    """Adjust brightness and contrast of the frame"""
    # Convert brightness from 0-100 scale to -100 to +100
    brightness_offset = (brightness - 50) * 2
    
    # Convert contrast from 0-100 scale to 0.1-3.0
    contrast_factor = 0.1 + (contrast / 100.0) * 2.9
    
    # Apply brightness and contrast adjustment
    adjusted_frame = cv2.convertScaleAbs(frame, alpha=contrast_factor, beta=brightness_offset)
    
    # Apply gamma correction for better visibility in dark conditions
    if brightness < 30:
        gamma = 0.5  # Brighten dark areas
        adjusted_frame = np.power(adjusted_frame / 255.0, gamma) * 255.0
        adjusted_frame = adjusted_frame.astype(np.uint8)
    
    return adjusted_frame

if __name__ == "__main__":
    test_brightness_controls() 