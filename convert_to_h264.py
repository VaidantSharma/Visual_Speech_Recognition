#!/usr/bin/env python3
"""
Convert videos to H.264 MP4 format for browser compatibility using ffmpeg
"""
import subprocess
import os
from pathlib import Path
import imageio_ffmpeg

def convert_to_h264(input_path, output_path):
    """Convert video to H.264 MP4 using ffmpeg"""
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_path,
        '-i', input_path,
        '-c:v', 'libx264',       # H.264 codec
        '-preset', 'medium',      # Encoding speed
        '-crf', '23',             # Quality (lower = better, 23 is default)
        '-pix_fmt', 'yuv420p',    # Pixel format for compatibility
        '-movflags', '+faststart', # Enable streaming
        '-y',                     # Overwrite output
        output_path
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return result.returncode == 0
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        return False

def main():
    script_dir = Path(__file__).parent
    video_dir = script_dir / "sample_videos"

    if not video_dir.exists():
        print(f"Error: {video_dir} not found!")
        return

    # Find all MPG files
    mpg_files = sorted(video_dir.glob("*.mpg"))

    print(f"Found {len(mpg_files)} MPG videos to convert to H.264")
    print(f"Using ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")
    print("="*70)

    success_count = 0
    for i, mpg_path in enumerate(mpg_files, 1):
        mp4_path = mpg_path.with_suffix('.mp4')

        print(f"\n[{i}/{len(mpg_files)}] Converting: {mpg_path.name}")

        if mp4_path.exists():
            # Check if it's already H.264
            print(f"  Removing old MP4...")
            mp4_path.unlink()

        if convert_to_h264(str(mpg_path), str(mp4_path)):
            size_mb = mp4_path.stat().st_size / (1024 * 1024)
            print(f"  ✓ Converted to H.264 ({size_mb:.1f} MB)")
            success_count += 1
        else:
            print(f"  ✗ Conversion failed")

    print("\n" + "="*70)
    print(f"✓ Conversion complete: {success_count}/{len(mpg_files)} videos")
    print(f"✓ H.264 MP4 files saved in: {video_dir}")

if __name__ == "__main__":
    main()
