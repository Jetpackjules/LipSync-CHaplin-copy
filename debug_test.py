import cv2
import time
import os
from pipelines.pipeline import InferencePipeline
import torch

def test_video_recording():
    """Test if video recording works"""
    print("Testing video recording...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        return False
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640 // 3)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // 3)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Camera resolution: {frame_width}x{frame_height}")
    
    # Record for 3 seconds
    output_path = "test_video.mp4"
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        16,  # fps
        (frame_width, frame_height),
        False  # grayscale
    )
    
    start_time = time.time()
    frame_count = 0
    
    print("Recording for 3 seconds... (you should see camera feed)")
    
    while time.time() - start_time < 3:
        ret, frame = cap.read()
        if ret:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out.write(gray)
            frame_count += 1
            
            # Show frame
            cv2.imshow('Test Recording', cv2.flip(gray, 1))
            cv2.waitKey(1)
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"Recorded {frame_count} frames")
    
    # Check if file was created
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path)
        print(f"Video file created: {output_path} ({file_size} bytes)")
        return output_path
    else:
        print("ERROR: Video file was not created!")
        return None

def test_model_loading():
    """Test if the model loads properly"""
    print("\nTesting model loading...")
    
    try:
        model = InferencePipeline(
            "./configs/LRS3_V_WER19.1.ini", 
            device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            detector="mediapipe", 
            face_track=True
        )
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None

def test_inference(model, video_path):
    """Test if inference works"""
    print(f"\nTesting inference on {video_path}...")
    
    try:
        result = model(video_path)
        print(f"Inference result: '{result}'")
        return result
    except Exception as e:
        print(f"ERROR during inference: {e}")
        return None

def test_ollama():
    """Test if Ollama is working"""
    print("\nTesting Ollama connection...")
    
    try:
        from ollama import chat
        response = chat(
            model='llama3.2',
            messages=[{'role': 'user', 'content': 'Say hello'}]
        )
        print(f"Ollama response: {response.message.content}")
        return True
    except Exception as e:
        print(f"ERROR with Ollama: {e}")
        return False

if __name__ == "__main__":
    print("=== Chaplin Debug Test ===\n")
    
    # Test 1: Video recording
    video_path = test_video_recording()
    
    if video_path:
        # Test 2: Model loading
        model = test_model_loading()
        
        if model:
            # Test 3: Inference
            result = test_inference(model, video_path)
            
            if result:
                # Test 4: Ollama
                test_ollama()
    
    # Cleanup
    if video_path and os.path.exists(video_path):
        os.remove(video_path)
        print(f"\nCleaned up {video_path}")
    
    print("\n=== Debug test complete ===") 