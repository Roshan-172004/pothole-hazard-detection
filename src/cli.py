"""Command-line interface for the application"""
import click
import cv2
from pathlib import Path
import json

from src.models.yolo_detector import PotholeDetector
from src.inference.video_processor import VideoProcessor
from src.inference.real_time_detector import RealTimeDetector
from src.geospatial.hazard_mapper import HazardMapper
from src.utils.logger import logger
from src.utils.config import Config

@click.group()
def cli():
    """Pothole & Road Hazard Detection CLI"""
    pass

@cli.command()
@click.option('--source', default=0, help='Camera index or video file path')
@click.option('--conf', default=0.5, help='Confidence threshold')
@click.option('--device', default='cuda', help='Device (cuda/cpu)')
def camera(source, conf, device):
    """Run real-time detection from camera"""
    config = Config()
    detector = PotholeDetector(
        model_path=config.model_config['models']['yolo_detector'],
        confidence_threshold=conf,
        device=device
    )
    
    rt_detector = RealTimeDetector(detector)
    rt_detector.start_camera_feed(camera_index=source, conf_threshold=conf)
    
    summary = rt_detector.get_hazard_summary()
    click.echo(f"Detection Summary: {json.dumps(summary, indent=2)}")

@cli.command()
@click.option('--video', required=True, help='Path to video file')
@click.option('--output', help='Output video path')
@click.option('--conf', default=0.5, help='Confidence threshold')
@click.option('--device', default='cuda', help='Device (cuda/cpu)')
def detect_video(video, output, conf, device):
    """Detect hazards in video file"""
    config = Config()
    detector = PotholeDetector(
        model_path=config.model_config['models']['yolo_detector'],
        confidence_threshold=conf,
        device=device
    )
    
    processor = VideoProcessor(detector, output_path=output)
    results = processor.process_video(video, conf_threshold=conf)
    
    click.echo(f"\nResults:")
    click.echo(f"  Total frames: {results['total_frames']}")
    click.echo(f"  Detections: {results['total_detections']}")
    click.echo(f"  Processing time: {results['processing_time']:.2f}s")
    click.echo(f"  Average FPS: {results['fps']:.2f}")
    
    if output:
        click.echo(f"  Output saved to: {output}")

@cli.command()
@click.option('--image', required=True, help='Path to image file')
@click.option('--conf', default=0.5, help='Confidence threshold')
@click.option('--device', default='cuda', help='Device (cuda/cpu)')
def detect_image(image, conf, device):
    """Detect hazards in single image"""
    config = Config()
    detector = PotholeDetector(
        model_path=config.model_config['models']['yolo_detector'],
        confidence_threshold=conf,
        device=device
    )
    
    img = cv2.imread(image)
    if img is None:
        click.echo(f"Error: Cannot read image {image}")
        return
    
    results = detector.detect(img, conf=conf)
    
    click.echo(f"Detections: {results['num_detections']}")
    for i, det in enumerate(results['detections']):
        click.echo(f"  {i+1}. {det['class']}: {det['confidence']:.2f}")

@cli.command()
@click.option('--output', default='hazard_heatmap.html', help='Output map file')
def create_map(output):
    """Create hazard heatmap"""
    mapper = HazardMapper()
    
    # Add sample hazards
    mapper.add_hazard(37.7749, -122.4194, 'pothole', 0.8)
    mapper.add_hazard(37.7750, -122.4195, 'crack', 0.6)
    mapper.add_hazard(37.7751, -122.4196, 'debris', 0.7)
    
    mapper.create_heatmap(output_path=output)
    click.echo(f"Heatmap created: {output}")

if __name__ == '__main__':
    cli()
