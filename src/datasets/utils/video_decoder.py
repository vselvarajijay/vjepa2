# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from abc import ABC, abstractmethod
from logging import getLogger

import numpy as np
import torch

# Try to import decord
try:
    from decord import VideoReader as DecordVideoReader, cpu as decord_cpu
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False
    DecordVideoReader = None
    decord_cpu = None

# Try to import torchvision
try:
    import torchvision.io
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    torchvision = None

# Try to import opencv
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    cv2 = None

logger = getLogger()


class VideoDecoder(ABC):
    """
    Abstract base class for video decoders.
    Implement this interface to create custom video decoders.
    """

    @abstractmethod
    def __init__(self, fname, num_threads=-1, ctx=None):
        """Initialize the decoder with a video file."""
        pass

    @abstractmethod
    def __len__(self):
        """Get the number of frames in the video."""
        pass

    @abstractmethod
    def get_avg_fps(self):
        """Get the average FPS of the video."""
        pass

    @abstractmethod
    def seek(self, pos):
        """Seek to a specific frame position."""
        pass

    @abstractmethod
    def get_batch(self, indices):
        """
        Get a batch of frames at the specified indices.
        Returns: numpy array of shape [T, H, W, 3] in RGB format
        """
        pass


class DecordVideoDecoder(VideoDecoder):
    """Video decoder using decord backend."""

    def __init__(self, fname, num_threads=-1, ctx=None):
        if not DECORD_AVAILABLE:
            raise RuntimeError("decord is not available. Please install it or use another decoder.")
        if ctx is None:
            ctx = decord_cpu(0)
        self._reader = DecordVideoReader(fname, num_threads=num_threads, ctx=ctx)

    def __len__(self):
        return len(self._reader)

    def get_avg_fps(self):
        return self._reader.get_avg_fps()

    def seek(self, pos):
        self._reader.seek(pos)

    def get_batch(self, indices):
        indices = np.asarray(indices)
        return self._reader.get_batch(indices).asnumpy()


class TorchvisionVideoDecoder(VideoDecoder):
    """Video decoder using torchvision backend."""

    def __init__(self, fname, num_threads=-1, ctx=None):
        if not TORCHVISION_AVAILABLE:
            raise RuntimeError("torchvision is not available. Please install it or use another decoder.")
        self.fname = fname
        self._num_frames = None
        self._fps = None

    def __len__(self):
        if self._num_frames is None:
            info = torchvision.io.read_video(self.fname, output_format="TCHW")
            self._num_frames = info[0].shape[0]
        return self._num_frames

    def get_avg_fps(self):
        if self._fps is None:
            # torchvision doesn't directly provide FPS
            self._fps = 30.0  # Default fallback
            warnings.warn("torchvision doesn't provide FPS directly, using default 30.0")
        return self._fps

    def seek(self, pos):
        # torchvision reads all frames, seeking is handled during get_batch
        pass

    def get_batch(self, indices):
        indices = np.asarray(indices)
        # Read entire video (torchvision limitation)
        video, audio, info = torchvision.io.read_video(self.fname, output_format="TCHW")
        # video is [T, C, H, W] in RGB
        frames = video[indices]  # [N, C, H, W]
        # Convert to [N, H, W, C] and to numpy
        frames = frames.permute(0, 2, 3, 1).numpy()  # [N, H, W, 3]
        return frames


class OpenCVVideoDecoder(VideoDecoder):
    """Video decoder using opencv backend."""

    def __init__(self, fname, num_threads=-1, ctx=None):
        if not OPENCV_AVAILABLE:
            raise RuntimeError("opencv is not available. Please install it or use another decoder.")
        self.fname = fname
        self._reader = cv2.VideoCapture(fname)
        if not self._reader.isOpened():
            raise RuntimeError(f"Failed to open video file: {fname}")
        self._num_frames = None
        self._fps = None

    def __len__(self):
        if self._num_frames is None:
            self._num_frames = int(self._reader.get(cv2.CAP_PROP_FRAME_COUNT))
        return self._num_frames

    def get_avg_fps(self):
        if self._fps is None:
            self._fps = self._reader.get(cv2.CAP_PROP_FPS)
        return self._fps

    def seek(self, pos):
        self._reader.set(cv2.CAP_PROP_POS_FRAMES, pos)

    def get_batch(self, indices):
        indices = np.asarray(indices)
        frames = []
        current_pos = int(self._reader.get(cv2.CAP_PROP_POS_FRAMES))

        for idx in indices:
            if idx != current_pos:
                self._reader.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self._reader.read()
            if not ret:
                # If frame can't be read, duplicate last frame or use zeros
                if len(frames) > 0:
                    frames.append(frames[-1])
                else:
                    # Create a black frame with same dimensions
                    h, w = frames[0].shape[:2] if frames else (224, 224)
                    frames.append(np.zeros((h, w, 3), dtype=np.uint8))
            else:
                # OpenCV returns BGR, convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            current_pos = idx + 1

        return np.stack(frames, axis=0)

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, "_reader") and self._reader is not None:
            self._reader.release()


def get_default_video_decoder():
    """
    Get the best available video decoder class.
    Returns the decoder class (not an instance) in order of preference:
    1. decord (if available) - best performance
    2. torchvision (always available, in requirements.txt) - default fallback
    3. opencv (always available, in requirements.txt) - last resort
    """
    if DECORD_AVAILABLE:
        return DecordVideoDecoder
    elif TORCHVISION_AVAILABLE:
        return TorchvisionVideoDecoder
    elif OPENCV_AVAILABLE:
        return OpenCVVideoDecoder
    else:
        raise RuntimeError(
            "No video decoder backend available. Please install one of:\n"
            "  - torchvision (recommended, already in requirements.txt)\n"
            "  - opencv-python (already in requirements.txt)\n"
            "  - decord (optional, may not work on macOS): pip install decord"
        )


# Export a cpu function for compatibility
def cpu(device_id=0):
    """Compatibility function for decord's cpu context."""
    if DECORD_AVAILABLE:
        return decord_cpu(device_id)
    return None

