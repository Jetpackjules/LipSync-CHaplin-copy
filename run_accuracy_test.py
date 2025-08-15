#!/usr/bin/env python3
"""
Simple script to run accuracy tests on MP4 files
Usage: python run_accuracy_test.py <video_path> <ground_truth_text> [output_dir]
"""

import sys
import os
from test_accuracy_framework import AccuracyTester

def main():
    if len(sys.argv) < 3:
        print("Usage: python run_accuracy_test.py <video_path> <ground_truth_text> [output_dir]")
        print("\nExample:")
        print("  python run_accuracy_test.py test_video.mp4 \"hello world\"")
        print("  python run_accuracy_test.py test_video.mp4 \"hello world\" my_results")
        return
    
    video_path = sys.argv[1]
    ground_truth = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "test_results"
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"ERROR: Video file not found: {video_path}")
        return
    
    print("="*60)
    print("CHAPLIN ENHANCEMENT METHOD ACCURACY TESTER")
    print("="*60)
    print(f"Video: {video_path}")
    print(f"Ground Truth: {ground_truth}")
    print(f"Output Directory: {output_dir}")
    print("="*60)
    
    # Initialize tester
    try:
        tester = AccuracyTester()
    except Exception as e:
        print(f"ERROR: Failed to initialize tester: {e}")
        return
    
    # Run tests
    try:
        results = tester.test_enhancement_methods(video_path, ground_truth, output_dir)
        print("\n" + "="*60)
        print("TESTING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Results saved in: {output_dir}")
    except Exception as e:
        print(f"ERROR: Testing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 