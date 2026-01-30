"""Run PPE detection on video with real-time display."""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from app.video_processor import process_video, get_default_video_source


def main():
    """Main entry point for video processing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process video with PPE detection")
    parser.add_argument("--video", "-v", type=str, help="Path to video file (default: data/sample_video.mp4 or webcam)")
    parser.add_argument("--output", "-o", type=str, help="Path to save annotated video")
    parser.add_argument("--no-display", action="store_true", help="Don't display video window")
    parser.add_argument("--conf", "-c", type=float, default=0.20, help="Detection confidence threshold")
    parser.add_argument("--max-frames", "-m", type=int, help="Maximum frames to process")
    
    args = parser.parse_args()
    
    # Determine video source
    source = args.video if args.video else get_default_video_source()
    
    # Output path
    output_path = None
    if args.output:
        output_path = Path(args.output)
    elif not args.no_display:
        # Default output to outputs folder
        output_path = Path(__file__).parent / "outputs" / "annotated_video.mp4"
    
    print("=" * 70)
    print("SecureSite: PPE Detection Video Processor")
    print("=" * 70)
    print(f"Source: {source}")
    print(f"Output: {output_path if output_path else 'None'}")
    print(f"Display: {not args.no_display}")
    print(f"Confidence: {args.conf}")
    print("=" * 70)
    print()
    
    try:
        stats = process_video(
            source=source,
            output_path=output_path,
            display=not args.no_display,
            conf_threshold=args.conf,
            max_frames=args.max_frames,
        )
        
        print()
        print("=" * 70)
        print("PROCESSING COMPLETE")
        print("=" * 70)
        print(f"Frames processed: {stats['frames_processed']}")
        print(f"Average workers per frame: {stats['avg_workers_per_frame']:.1f}")
        print(f"Total helmets detected: {stats['total_helmets']}")
        print(f"Total vests detected: {stats['total_vests']}")
        print(f"Zone violations: {stats['zone_violations']}")
        print(f"Average compliance: {stats['avg_compliance']*100:.1f}%")
        print("=" * 70)
        
        if output_path:
            print(f"\nAnnotated video saved to: {output_path}")
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
