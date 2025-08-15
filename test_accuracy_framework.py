import cv2
import numpy as np
import os
import time
import json
from datetime import datetime
from pipelines.pipeline import InferencePipeline
from pipelines.detectors.mediapipe.mouth_cropper import MouthCropper
from pipelines.detectors.mediapipe.lip_enhancer import LipEnhancer
from pipelines.detectors.mediapipe.enhanced_video_process import EnhancedVideoProcess
import torch

class AccuracyTester:
    def __init__(self, config_filename="./configs/LRS3_V_WER19.1.ini", device="cpu"):
        """
        Initialize the accuracy testing framework
        
        Args:
            config_filename: Path to the VSR model config
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.config_filename = config_filename
        self.device = device
        
        # Initialize VSR model
        print("Loading VSR model...")
        self.vsr_model = InferencePipeline(
            config_filename, 
            device=torch.device(device),
            detector="mediapipe", 
            face_track=True
        )
        print("VSR model loaded successfully!")
        
        # Initialize enhancement components
        self.mouth_cropper = MouthCropper(crop_size=128, margin_ratio=0.3, convert_gray=True)
        self.lip_enhancer = LipEnhancer()
        
        # Define enhancement methods to test
        self.enhancement_methods = {
            "original": "No enhancement",
            "basic_sharpening": "Basic unsharp masking",
            "basic_noise_reduction": "Basic bilateral filtering",
            "basic_edge_enhancement": "Basic edge enhancement",
            "basic_histogram_eq": "Basic adaptive histogram equalization",
            "freq_filtering": "Frequency domain filtering",
            "morphological": "Morphological operations",
            "gabor_filtering": "Gabor filtering",
            "multi_scale": "Multi-scale enhancement",
            "contrast_stretching": "Contrast stretching",
            "retinex": "Retinex illumination normalization",
            "comprehensive": "All techniques combined"
        }
        
    def extract_frames(self, video_path):
        """Extract frames from video file"""
        print(f"Extracting frames from {video_path}...")
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        cap.release()
        print(f"Extracted {len(frames)} frames")
        return frames
    
    def apply_enhancement_method(self, frames, method_name):
        """Apply specific enhancement method to frames"""
        print(f"Applying {method_name}...")
        
        if method_name == "original":
            return frames
        
        enhanced_frames = []
        
        for frame in frames:
            # Apply brightness adjustment first (if needed)
            frame = self.adjust_brightness(frame, brightness=70, contrast=60)
            
            # Apply specific enhancement method
            if method_name == "basic_sharpening":
                enhanced = self.apply_sharpening(frame)
            elif method_name == "basic_noise_reduction":
                enhanced = self.apply_noise_reduction(frame)
            elif method_name == "basic_edge_enhancement":
                enhanced = self.apply_edge_enhancement(frame)
            elif method_name == "basic_histogram_eq":
                enhanced = self.apply_histogram_equalization(frame)
            elif method_name == "freq_filtering":
                enhanced = self.lip_enhancer.apply_frequency_domain_filtering(frame)
            elif method_name == "morphological":
                enhanced = self.lip_enhancer.apply_morphological_operations(frame)
            elif method_name == "gabor_filtering":
                enhanced = self.lip_enhancer.apply_gabor_filtering(frame)
            elif method_name == "multi_scale":
                enhanced = self.lip_enhancer.apply_multi_scale_enhancement(frame)
            elif method_name == "contrast_stretching":
                enhanced = self.lip_enhancer.apply_contrast_stretching(frame)
            elif method_name == "retinex":
                enhanced = self.lip_enhancer.apply_retinex_enhancement(frame)
            elif method_name == "comprehensive":
                enhanced = self.lip_enhancer.enhance_lips(frame, 
                    techniques=['freq', 'morph', 'contrast', 'retinex'])
            else:
                enhanced = frame
            
            enhanced_frames.append(enhanced)
        
        return enhanced_frames
    
    def adjust_brightness(self, frame, brightness=50, contrast=50):
        """Adjust brightness and contrast"""
        brightness_offset = (brightness - 50) * 2
        contrast_factor = 0.1 + (contrast / 100.0) * 2.9
        adjusted = cv2.convertScaleAbs(frame, alpha=contrast_factor, beta=brightness_offset)
        return adjusted
    
    def apply_sharpening(self, frame):
        """Apply unsharp masking"""
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
        sharpened = cv2.addWeighted(frame, 1.5, blurred, -0.5, 0)
        return sharpened
    
    def apply_noise_reduction(self, frame):
        """Apply bilateral filtering"""
        denoised = cv2.bilateralFilter(frame, 9, 75, 75)
        return denoised
    
    def apply_edge_enhancement(self, frame):
        """Apply edge enhancement"""
        edges = cv2.Laplacian(frame, cv2.CV_64F)
        edges = np.uint8(np.absolute(edges))
        enhanced = cv2.addWeighted(frame, 1.0, edges, 0.3, 0)
        return enhanced
    
    def apply_histogram_equalization(self, frame):
        """Apply adaptive histogram equalization"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        equalized = clahe.apply(frame)
        return equalized
    
    def save_enhanced_video(self, frames, output_path, fps=25):
        """Save enhanced frames as video"""
        if len(frames) == 0:
            return False
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=False)
        
        for frame in frames:
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out.write(frame)
        
        out.release()
        return True
    
    def run_vsr_inference(self, video_path):
        """Run VSR inference on video file"""
        try:
            start_time = time.time()
            result = self.vsr_model(video_path)
            inference_time = time.time() - start_time
            
            return {
                "transcription": result,
                "inference_time": inference_time,
                "success": True
            }
        except Exception as e:
            return {
                "transcription": "",
                "inference_time": 0,
                "success": False,
                "error": str(e)
            }
    
    def calculate_accuracy_metrics(self, predicted, ground_truth):
        """Calculate accuracy metrics (placeholder for now)"""
        # This is a simplified metric - you can implement more sophisticated ones
        if not predicted or not ground_truth:
            return {"word_accuracy": 0, "character_accuracy": 0}
        
        # Simple word-level accuracy
        pred_words = predicted.lower().split()
        gt_words = ground_truth.lower().split()
        
        if len(gt_words) == 0:
            return {"word_accuracy": 0, "character_accuracy": 0}
        
        correct_words = sum(1 for word in pred_words if word in gt_words)
        word_accuracy = correct_words / len(gt_words)
        
        # Simple character-level accuracy
        pred_chars = list(predicted.lower().replace(" ", ""))
        gt_chars = list(ground_truth.lower().replace(" ", ""))
        
        if len(gt_chars) == 0:
            return {"word_accuracy": word_accuracy, "character_accuracy": 0}
        
        correct_chars = sum(1 for char in pred_chars if char in gt_chars)
        char_accuracy = correct_chars / len(gt_chars)
        
        return {
            "word_accuracy": word_accuracy,
            "character_accuracy": char_accuracy
        }
    
    def test_enhancement_methods(self, video_path, ground_truth_text, output_dir="test_results"):
        """
        Test all enhancement methods on the provided video
        
        Args:
            video_path: Path to input MP4 file
            ground_truth_text: Expected transcription
            output_dir: Directory to save results
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract frames
        frames = self.extract_frames(video_path)
        if len(frames) == 0:
            print("ERROR: No frames extracted from video!")
            return
        
        results = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"\n{'='*60}")
        print(f"TESTING ENHANCEMENT METHODS")
        print(f"Video: {video_path}")
        print(f"Ground Truth: {ground_truth_text}")
        print(f"Output Directory: {output_dir}")
        print(f"{'='*60}\n")
        
        for method_name, method_description in self.enhancement_methods.items():
            print(f"\n--- Testing {method_name}: {method_description} ---")
            
            # Apply enhancement method
            enhanced_frames = self.apply_enhancement_method(frames, method_name)
            
            # Save enhanced video
            enhanced_video_path = os.path.join(output_dir, f"{timestamp}_{method_name}.mp4")
            video_saved = self.save_enhanced_video(enhanced_frames, enhanced_video_path)
            
            if not video_saved:
                print(f"  ERROR: Failed to save enhanced video for {method_name}")
                results[method_name] = {
                    "description": method_description,
                    "success": False,
                    "error": "Failed to save video"
                }
                continue
            
            # Run VSR inference
            print(f"  Running VSR inference...")
            inference_result = self.run_vsr_inference(enhanced_video_path)
            
            if not inference_result["success"]:
                print(f"  ERROR: VSR inference failed: {inference_result.get('error', 'Unknown error')}")
                results[method_name] = {
                    "description": method_description,
                    "success": False,
                    "error": inference_result.get('error', 'VSR inference failed')
                }
                continue
            
            # Calculate accuracy metrics
            transcription = inference_result["transcription"]
            metrics = self.calculate_accuracy_metrics(transcription, ground_truth_text)
            
            # Store results
            results[method_name] = {
                "description": method_description,
                "success": True,
                "transcription": transcription,
                "inference_time": inference_result["inference_time"],
                "word_accuracy": metrics["word_accuracy"],
                "character_accuracy": metrics["character_accuracy"],
                "video_path": enhanced_video_path
            }
            
            print(f"  Transcription: {transcription}")
            print(f"  Word Accuracy: {metrics['word_accuracy']:.3f}")
            print(f"  Character Accuracy: {metrics['character_accuracy']:.3f}")
            print(f"  Inference Time: {inference_result['inference_time']:.2f}s")
        
        # Generate comprehensive report
        self.generate_report(results, ground_truth_text, output_dir, timestamp)
        
        return results
    
    def generate_report(self, results, ground_truth, output_dir, timestamp):
        """Generate comprehensive test report"""
        report_path = os.path.join(output_dir, f"{timestamp}_accuracy_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("ENHANCEMENT METHOD ACCURACY TEST REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Ground Truth: {ground_truth}\n\n")
            
            # Sort results by word accuracy
            sorted_results = sorted(
                [(k, v) for k, v in results.items() if v.get("success", False)],
                key=lambda x: x[1].get("word_accuracy", 0),
                reverse=True
            )
            
            f.write("RESULTS RANKED BY WORD ACCURACY:\n")
            f.write("-"*60 + "\n")
            
            for i, (method_name, result) in enumerate(sorted_results, 1):
                f.write(f"{i:2d}. {method_name:20s} | ")
                f.write(f"Word Acc: {result['word_accuracy']:.3f} | ")
                f.write(f"Char Acc: {result['character_accuracy']:.3f} | ")
                f.write(f"Time: {result['inference_time']:.2f}s\n")
                f.write(f"     Transcription: {result['transcription']}\n")
                f.write(f"     Description: {result['description']}\n\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("RECOMMENDATIONS:\n")
            f.write("="*80 + "\n")
            
            if sorted_results:
                best_method = sorted_results[0]
                f.write(f"Best performing method: {best_method[0]}\n")
                f.write(f"Word Accuracy: {best_method[1]['word_accuracy']:.3f}\n")
                f.write(f"Character Accuracy: {best_method[1]['character_accuracy']:.3f}\n\n")
                
                f.write("Top 3 methods:\n")
                for i, (method_name, result) in enumerate(sorted_results[:3], 1):
                    f.write(f"{i}. {method_name}: {result['description']}\n")
        
        print(f"\nReport saved to: {report_path}")
        
        # Also save JSON results
        json_path = os.path.join(output_dir, f"{timestamp}_results.json")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"JSON results saved to: {json_path}")

def main():
    """Main function to run accuracy testing"""
    print("Chaplin Enhancement Method Accuracy Tester")
    print("="*50)
    
    # Get input from user
    video_path = input("Enter path to MP4 file: ").strip()
    ground_truth = input("Enter the expected transcription: ").strip()
    output_dir = input("Enter output directory (default: test_results): ").strip()
    
    if not output_dir:
        output_dir = "test_results"
    
    if not os.path.exists(video_path):
        print(f"ERROR: Video file not found: {video_path}")
        return
    
    # Initialize tester
    tester = AccuracyTester()
    
    # Run tests
    results = tester.test_enhancement_methods(video_path, ground_truth, output_dir)
    
    print("\n" + "="*50)
    print("TESTING COMPLETED!")
    print("="*50)

if __name__ == "__main__":
    main() 