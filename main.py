"""Main application entry point"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.yolo_detector import PotholeDetector
from src.models.audio_classifier import AudioAnalyzer
from src.inference.video_processor import VideoProcessor
from src.inference.real_time_detector import RealTimeDetector
from src.geospatial.hazard_mapper import HazardMapper
from src.utils.logger import logger
from src.utils.config import Config

def main():
    """Main application"""
    parser = argparse.ArgumentParser(description='Pothole & Road Hazard Detection System')
    parser.add_argument('--mode', type=str, choices=['camera', 'video', 'image'], 
                       default='camera', help='Detection mode')
    parser.add_argument('--source', type=str, help='Video file or image path')
    parser.add_argument('--output', type=str, help='Output video path')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    
    logger.info("Initializing Pothole Detection System...")
    
    try:
        # Initialize detector
        detector = PotholeDetector(
            model_path=config.model_config['models']['yolo_detector'],
            confidence_threshold=args.conf,
            device=args.device
        )
        logger.info("✓ Detector initialized")
        
        if args.mode == 'camera':
            logger.info("Starting real-time detection from camera...")
            rt_detector = RealTimeDetector(detector)
            rt_detector.start_camera_feed(conf_threshold=args.conf)
            
            # Print summary
            summary = rt_detector.get_hazard_summary()
            logger.info(f"Detection Summary: {summary}")
        
        elif args.mode == 'video':
            if not args.source:
                logger.error("Video file path required for video mode")
                return
            
            logger.info(f"Processing video: {args.source}")
            processor = VideoProcessor(detector, output_path=args.output)
            results = processor.process_video(args.source, conf_threshold=args.conf)
            
            logger.info(f"Video processing complete:")
            logger.info(f"  Total frames: {results['total_frames']}")
            logger.info(f"  Detections: {results['total_detections']}")
            logger.info(f"  Processing time: {results['processing_time']:.2f}s")
            logger.info(f"  Average FPS: {results['fps']:.2f}")
            
            if args.output:
                logger.info(f"Output saved to: {args.output}")
        
        else:
            logger.error(f"Unknown mode: {args.mode}")
    
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
