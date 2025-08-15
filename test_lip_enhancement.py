import cv2
import numpy as np
from pipelines.detectors.mediapipe.mouth_cropper import MouthCropper
from pipelines.detectors.mediapipe.lip_enhancer import LipEnhancer

def test_lip_enhancement():
    """Test all advanced lip enhancement techniques"""
    print("Testing Advanced Lip Enhancement Techniques...")
    print("Use the sliders to adjust enhancement parameters")
    print("Press 'q' to quit, 's' to save comparison")
    
    # Initialize components
    cropper = MouthCropper(crop_size=128, margin_ratio=0.3, convert_gray=True)
    enhancer = LipEnhancer()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Create control windows
    cv2.namedWindow("Enhancement Controls", cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar('Freq Low Cutoff', "Enhancement Controls", 10, 50, lambda x: None)
    cv2.createTrackbar('Freq High Cutoff', "Enhancement Controls", 50, 100, lambda x: None)
    cv2.createTrackbar('Morph Kernel', "Enhancement Controls", 3, 10, lambda x: None)
    cv2.createTrackbar('Gabor Sigma', "Enhancement Controls", 3, 10, lambda x: None)
    cv2.createTrackbar('Retinex Sigma', "Enhancement Controls", 30, 100, lambda x: None)
    cv2.createTrackbar('Contrast Lower %', "Enhancement Controls", 5, 20, lambda x: None)
    cv2.createTrackbar('Contrast Upper %', "Enhancement Controls", 95, 100, lambda x: None)
    
    # Technique toggles
    cv2.createTrackbar('Use Frequency', "Enhancement Controls", 1, 1, lambda x: None)
    cv2.createTrackbar('Use Morphology', "Enhancement Controls", 1, 1, lambda x: None)
    cv2.createTrackbar('Use Gabor', "Enhancement Controls", 0, 1, lambda x: None)
    cv2.createTrackbar('Use Multi-scale', "Enhancement Controls", 0, 1, lambda x: None)
    cv2.createTrackbar('Use Contrast', "Enhancement Controls", 1, 1, lambda x: None)
    cv2.createTrackbar('Use Retinex', "Enhancement Controls", 0, 1, lambda x: None)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get current slider values
        freq_low = cv2.getTrackbarPos('Freq Low Cutoff', "Enhancement Controls")
        freq_high = cv2.getTrackbarPos('Freq High Cutoff', "Enhancement Controls")
        morph_kernel = cv2.getTrackbarPos('Morph Kernel', "Enhancement Controls")
        gabor_sigma = cv2.getTrackbarPos('Gabor Sigma', "Enhancement Controls")
        retinex_sigma = cv2.getTrackbarPos('Retinex Sigma', "Enhancement Controls")
        contrast_lower = cv2.getTrackbarPos('Contrast Lower %', "Enhancement Controls")
        contrast_upper = cv2.getTrackbarPos('Contrast Upper %', "Enhancement Controls")
        
        # Get technique toggles
        use_freq = cv2.getTrackbarPos('Use Frequency', "Enhancement Controls")
        use_morph = cv2.getTrackbarPos('Use Morphology', "Enhancement Controls")
        use_gabor = cv2.getTrackbarPos('Use Gabor', "Enhancement Controls")
        use_multi = cv2.getTrackbarPos('Use Multi-scale', "Enhancement Controls")
        use_contrast = cv2.getTrackbarPos('Use Contrast', "Enhancement Controls")
        use_retinex = cv2.getTrackbarPos('Use Retinex', "Enhancement Controls")
        
        # Process frame with mouth cropper
        mouth_crop, landmarks = cropper.process_frame(frame)
        
        if mouth_crop is not None:
            # Apply different enhancement techniques
            enhanced = mouth_crop.copy()
            
            # Frequency domain filtering
            if use_freq:
                enhanced = enhancer.apply_frequency_domain_filtering(enhanced, freq_low, freq_high)
            
            # Morphological operations
            if use_morph:
                enhanced = enhancer.apply_morphological_operations(enhanced, morph_kernel)
            
            # Gabor filtering
            if use_gabor:
                enhanced = enhancer.apply_gabor_filtering(enhanced, sigma=gabor_sigma)
            
            # Multi-scale enhancement
            if use_multi:
                enhanced = enhancer.apply_multi_scale_enhancement(enhanced)
            
            # Contrast stretching
            if use_contrast:
                enhanced = enhancer.apply_contrast_stretching(enhanced, contrast_lower, contrast_upper)
            
            # Retinex enhancement
            if use_retinex:
                enhanced = enhancer.apply_retinex_enhancement(enhanced, retinex_sigma)
            
            # Create comparison display
            # Original mouth crop
            cv2.imshow('Original Mouth', mouth_crop)
            
            # Enhanced mouth crop
            cv2.imshow('Enhanced Mouth', enhanced)
            
            # Side-by-side comparison
            comparison = np.hstack([mouth_crop, enhanced])
            cv2.imshow('Before vs After', comparison)
            
            # Show enhancement info
            info_frame = np.zeros((300, 400, 3), dtype=np.uint8)
            cv2.putText(info_frame, f"Freq: {freq_low}-{freq_high} {'ON' if use_freq else 'OFF'}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Morph: {morph_kernel} {'ON' if use_morph else 'OFF'}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Gabor: {gabor_sigma} {'ON' if use_gabor else 'OFF'}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Multi-scale: {'ON' if use_multi else 'OFF'}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Contrast: {contrast_lower}-{contrast_upper}% {'ON' if use_contrast else 'OFF'}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, f"Retinex: {retinex_sigma} {'ON' if use_retinex else 'OFF'}", (10, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(info_frame, "Left: Original | Right: Enhanced", (10, 220), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(info_frame, "Toggle techniques with sliders", (10, 250), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Enhancement Info', info_frame)
            
        else:
            # If no mouth detected, show blank frames
            cv2.imshow('Original Mouth', np.zeros((128, 128), dtype=np.uint8))
            cv2.imshow('Enhanced Mouth', np.zeros((128, 128), dtype=np.uint8))
            cv2.imshow('Before vs After', np.zeros((128, 256), dtype=np.uint8))
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and mouth_crop is not None:
            # Save comparison
            comparison = np.hstack([mouth_crop, enhanced])
            cv2.imwrite('lip_enhancement_comparison.jpg', comparison)
            print("Saved comparison as 'lip_enhancement_comparison.jpg'")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Lip enhancement test completed!")

if __name__ == "__main__":
    test_lip_enhancement() 