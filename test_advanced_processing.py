import cv2
import numpy as np
from pipelines.detectors.mediapipe.mouth_cropper import MouthCropper

def apply_sharpening(frame, strength=1.5):
    """Apply unsharp masking for better detail"""
    blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
    sharpened = cv2.addWeighted(frame, strength, blurred, -(strength-1), 0)
    return sharpened

def apply_noise_reduction(frame, d=9, sigma_color=75, sigma_space=75):
    """Apply bilateral filtering to reduce noise while preserving edges"""
    denoised = cv2.bilateralFilter(frame, d, sigma_color, sigma_space)
    return denoised

def apply_edge_enhancement(frame, strength=0.3):
    """Enhance edges for better lip contour visibility"""
    edges = cv2.Laplacian(frame, cv2.CV_64F)
    edges = np.uint8(np.absolute(edges))
    enhanced = cv2.addWeighted(frame, 1.0, edges, strength, 0)
    return enhanced

def apply_histogram_equalization(frame, clip_limit=2.0, tile_size=8):
    """Apply adaptive histogram equalization for better contrast"""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    equalized = clahe.apply(frame)
    return equalized

def apply_gamma_correction(frame, gamma=1.0):
    """Apply gamma correction"""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    corrected = cv2.LUT(frame, table)
    return corrected

def test_advanced_processing():
    """Test all advanced post-processing techniques"""
    print("Testing Advanced Post-Processing Techniques...")
    print("Use the sliders to adjust processing parameters")
    print("Press 'q' to quit, 's' to save comparison")
    
    # Initialize mouth cropper
    cropper = MouthCropper(crop_size=128, margin_ratio=0.3, convert_gray=True)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Create control windows
    cv2.namedWindow("Processing Controls", cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar('Sharpening', "Processing Controls", 15, 30, lambda x: None)
    cv2.createTrackbar('Noise Reduction', "Processing Controls", 9, 20, lambda x: None)
    cv2.createTrackbar('Edge Enhancement', "Processing Controls", 3, 10, lambda x: None)
    cv2.createTrackbar('Histogram EQ', "Processing Controls", 20, 50, lambda x: None)
    cv2.createTrackbar('Gamma', "Processing Controls", 10, 20, lambda x: None)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get current slider values
        sharpening = cv2.getTrackbarPos('Sharpening', "Processing Controls") / 10.0
        noise_reduction = cv2.getTrackbarPos('Noise Reduction', "Processing Controls")
        edge_enhancement = cv2.getTrackbarPos('Edge Enhancement', "Processing Controls") / 10.0
        histogram_eq = cv2.getTrackbarPos('Histogram EQ', "Processing Controls") / 10.0
        gamma = cv2.getTrackbarPos('Gamma', "Processing Controls") / 10.0
        
        # Process frame with mouth cropper
        mouth_crop, landmarks = cropper.process_frame(frame)
        
        if mouth_crop is not None:
            # Apply different processing techniques
            processed = mouth_crop.copy()
            
            # Noise reduction
            if noise_reduction > 0:
                processed = apply_noise_reduction(processed, d=noise_reduction)
            
            # Sharpening
            if sharpening > 0:
                processed = apply_sharpening(processed, strength=sharpening)
            
            # Edge enhancement
            if edge_enhancement > 0:
                processed = apply_edge_enhancement(processed, strength=edge_enhancement)
            
            # Histogram equalization
            if histogram_eq > 0:
                processed = apply_histogram_equalization(processed, clip_limit=histogram_eq)
            
            # Gamma correction
            if gamma != 1.0:
                processed = apply_gamma_correction(processed, gamma=gamma)
            
            # Create comparison display
            # Original mouth crop
            cv2.imshow('Original Mouth', mouth_crop)
            
            # Processed mouth crop
            cv2.imshow('Processed Mouth', processed)
            
            # Side-by-side comparison
            comparison = np.hstack([mouth_crop, processed])
            cv2.imshow('Before vs After', comparison)
            
            # Show processing info
            info_frame = np.zeros((200, 400, 3), dtype=np.uint8)
            cv2.putText(info_frame, f"Sharpening: {sharpening:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Noise Reduction: {noise_reduction}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Edge Enhancement: {edge_enhancement:.1f}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Histogram EQ: {histogram_eq:.1f}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Gamma: {gamma:.1f}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(info_frame, "Left: Original | Right: Processed", (10, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Processing Info', info_frame)
            
        else:
            # If no mouth detected, show original frame
            cv2.imshow('Original Mouth', np.zeros((128, 128), dtype=np.uint8))
            cv2.imshow('Processed Mouth', np.zeros((128, 128), dtype=np.uint8))
            cv2.imshow('Before vs After', np.zeros((128, 256), dtype=np.uint8))
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and mouth_crop is not None:
            # Save comparison
            comparison = np.hstack([mouth_crop, processed])
            cv2.imwrite('mouth_processing_comparison.jpg', comparison)
            print("Saved comparison as 'mouth_processing_comparison.jpg'")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Advanced processing test completed!")

if __name__ == "__main__":
    test_advanced_processing() 