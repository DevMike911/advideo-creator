"""Shared utility functions used across engine modules."""


def get_video_duration(path: str) -> float:
    """Get the duration of a video file in seconds using moviepy.

    Args:
        path: Path to the video file.

    Returns:
        Duration in seconds, or 0.0 if the file cannot be read.
    """
    try:
        from moviepy import VideoFileClip

        clip = VideoFileClip(path)
        duration = clip.duration
        clip.close()
        return duration
    except Exception:
        return 0.0
