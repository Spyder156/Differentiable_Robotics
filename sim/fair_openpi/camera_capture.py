"""Opt-in full-rate RGB capture for individually named native evaluation episodes."""
import logging
import os
from pathlib import Path
import tempfile

import numpy as np


RGB_SHAPE = (256, 256, 3)


class CameraCapture:
    """Spool native pixels to temporary files and atomically publish an NPZ at episode end."""

    def __init__(self, target, resources):
        self.target = target
        target.parent.mkdir(parents=True, exist_ok=True)
        self.spools = [resources.enter_context(tempfile.TemporaryFile(dir=target.parent)) for _ in range(2)]
        self.frames = 0
        self.failed = False

    def append(self, observation):
        if self.failed:
            return
        try:
            for key, stream in zip(("img", "wrist"), self.spools):
                rgb = observation[key]
                if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8:
                    raise ValueError(f"{key} is {rgb.shape} {rgb.dtype}, expected native uint8 RGB")
                stream.write(np.ascontiguousarray(rgb).data)
            self.frames += 1
        except (OSError, ValueError, MemoryError) as error:
            self.failed = True
            logging.warning("Camera capture stopped for %s: %s", self.target, error)

    def publish(self, initial, steps, success):
        if self.failed:
            return
        temporary = None
        try:
            if self.frames != steps + 1:
                raise ValueError(f"Observed {self.frames} frames for {steps} controls")
            shape = (self.frames, *RGB_SHAPE)
            for stream in self.spools:
                stream.flush()
            front, wrist = [np.memmap(stream, mode="r", dtype=np.uint8, shape=shape) for stream in self.spools]
            with tempfile.NamedTemporaryFile(dir=self.target.parent, prefix=".rgb-", delete=False) as archive:
                temporary = Path(archive.name)
                np.savez_compressed(archive, frames=np.arange(self.frames), front=front, wrist=wrist,
                                    initial=initial, steps=steps, success=success)
            temporary.replace(self.target)
        except (OSError, ValueError, MemoryError) as error:
            logging.warning("Camera sidecar unavailable for %s: %s", self.target, error)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def selected_captures(checkpoint, filenames, resources):
    """OPENPI_CAMERA_TAKES accepts comma-separated exact checkpoint/filename.npz entries.

    OPENPI_CAMERA_DIR is the absolute per-study sidecar directory on the pod or HDD,
    e.g. /workspace/presentation/project_hd_source/feedback_repair.
    """
    selected = {take.strip() for take in os.environ.get("OPENPI_CAMERA_TAKES", "").split(",") if take.strip()}
    result = [None] * len(filenames)
    if not selected:
        return result
    directory = Path(os.environ.get("OPENPI_CAMERA_DIR", ""))
    if not directory.is_absolute():
        logging.warning("Skipping selected camera capture, OPENPI_CAMERA_DIR needs an absolute path")
        return result
    for i, filename in enumerate(filenames):
        key = Path(checkpoint) / filename
        if key.as_posix() in selected:
            try:
                result[i] = CameraCapture(directory / key, resources)
            except OSError as error:
                logging.warning("Cannot start camera capture for %s: %s", key, error)
    return result
