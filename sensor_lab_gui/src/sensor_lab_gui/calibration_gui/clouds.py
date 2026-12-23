"""Point-cloud streams of the calibrated cameras, subsampled for display."""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

FLOAT32 = 7


@dataclass
class CameraStream:
    topic: str
    points: Optional[np.ndarray] = None
    frame_id: str = ""
    total_points: int = 0
    stamps: deque = field(default_factory=lambda: deque(maxlen=20))

    def rate(self) -> float:
        if len(self.stamps) < 2 or time.time() - self.stamps[-1] > 2.0:
            return 0.0
        return (len(self.stamps) - 1) / max(self.stamps[-1] - self.stamps[0], 1e-6)


def cloud_to_xyz(message, max_points: int) -> np.ndarray:
    """Finite x, y, z of a PointCloud2 as float64, evenly subsampled to at most max_points."""
    offsets = {f.name: f.offset for f in message.fields if f.datatype == FLOAT32}
    if not all(axis in offsets for axis in "xyz"):
        return np.zeros((0, 3))
    count = message.width * message.height
    if count == 0:
        return np.zeros((0, 3))
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                      "offsets": [offsets["x"], offsets["y"], offsets["z"]], "itemsize": message.point_step})
    if message.is_bigendian:
        dtype = dtype.newbyteorder(">")
    data = np.frombuffer(message.data, dtype=np.uint8)
    if message.row_step == message.width * message.point_step:
        cloud = np.frombuffer(data[:count * message.point_step].tobytes(), dtype=dtype)
    else:
        rows = data[:message.height * message.row_step].reshape(message.height, message.row_step)
        cloud = np.frombuffer(rows[:, :message.width * message.point_step].tobytes(), dtype=dtype)
    stride = max(1, count // (max_points * 2))
    cloud = cloud[::stride]
    xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1).astype(np.float64)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) > max_points:
        xyz = xyz[np.linspace(0, len(xyz) - 1, max_points).astype(int)]
    return xyz


class LiveClouds:
    """Subscribes to the camera topics once a ROS master is reachable."""

    def __init__(self, topics: Dict[str, str], max_points: int):
        self.max_points = max_points
        self.streams = {name: CameraStream(topic) for name, topic in topics.items()}
        self.lock = threading.Lock()
        self.subscribers: List = []
        self.lidar_topic = ""
        self.lidar_scans = deque(maxlen=30)
        self.node_started = False
        self.needs_resubscribe = False
        self._master_checked_at = 0.0
        self._master_online = False

    def master_online(self) -> bool:
        """Whether ROS_MASTER_URI answers quickly. A missing master must not block the UI thread."""
        now = time.time()
        if now - self._master_checked_at < 1.5:
            return self._master_online
        self._master_checked_at = now
        self._master_online = self._probe_master()
        return self._master_online

    @staticmethod
    def _probe_master() -> bool:
        import os
        import socket
        from urllib.parse import urlparse
        uri = os.environ.get("ROS_MASTER_URI", "http://localhost:11311")
        parsed = urlparse(uri)
        host = parsed.hostname or "localhost"
        port = parsed.port or 11311
        try:
            with socket.create_connection((host, port), 0.4):
                pass
        except OSError:
            return False
        import rosgraph
        try:
            return bool(rosgraph.is_master_online())
        except Exception:
            return False

    def online(self) -> bool:
        """The node exists and the master is still reachable. node_started stays true after roscore exits."""
        return self.node_started and self.master_online()

    def ensure_connected(self) -> bool:
        """Connects, or resubscribes after the master returns. False while roscore is down."""
        if not self.master_online():
            if self.node_started:
                self.needs_resubscribe = True
            return False
        if not self.node_started:
            return self.connect()
        if self.needs_resubscribe:
            self.needs_resubscribe = False
            self._subscribe()
        return True

    def connect(self) -> bool:
        """Starts the node and the subscribers; returns False while no master is running."""
        if self.node_started:
            return self.online()
        if not self.master_online():
            return False
        import rospy
        rospy.init_node("calibration_gui", anonymous=True, disable_signals=True)
        self.node_started = True
        self.needs_resubscribe = False
        self._subscribe()
        return True

    def set_lidar_topic(self, topic: str):
        """Subscribes to one LaserScan topic. Safe to call before the master is up."""
        self.lidar_topic = topic or ""
        if self.node_started:
            self._subscribe()

    def lidar_scans_since(self, started: float) -> List[np.ndarray]:
        with self.lock:
            return [points for stamp, points in self.lidar_scans if stamp >= started]

    def set_topics(self, topics: Dict[str, str]):
        """Subscribes to exactly these cameras. Safe to call before the master is up."""
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.subscribers = []
        with self.lock:
            self.streams = {name: CameraStream(topic) for name, topic in topics.items()}
        if self.node_started:
            self._subscribe()

    def _subscribe(self):
        import rospy
        from sensor_msgs.msg import LaserScan, PointCloud2
        for subscriber in self.subscribers:
            try:
                subscriber.unregister()
            except Exception:
                pass
        self.subscribers = []
        with self.lock:
            topics = [(name, stream.topic) for name, stream in self.streams.items()]
        for name, topic in topics:
            if topic:
                self.subscribers.append(rospy.Subscriber(topic, PointCloud2, self._callback, name,
                                                         queue_size=1, buff_size=1 << 24))
        if self.lidar_topic:
            self.subscribers.append(rospy.Subscriber(self.lidar_topic, LaserScan, self._lidar_callback,
                                                     queue_size=5))

    def _callback(self, message, name):
        points = cloud_to_xyz(message, self.max_points)
        with self.lock:
            stream = self.streams.get(name)
            if stream is None:
                return
            stream.points = points
            stream.frame_id = message.header.frame_id
            stream.total_points = message.width * message.height
            stream.stamps.append(time.time())

    def _lidar_callback(self, message):
        from .lidar_measure import scan_to_laser_xy
        points = scan_to_laser_xy(message.ranges, message.angle_min, message.angle_increment,
                                  message.range_min, message.range_max)
        with self.lock:
            self.lidar_scans.append((time.time(), points))

    def snapshot(self) -> Dict[str, CameraStream]:
        with self.lock:
            return {name: CameraStream(s.topic, s.points, s.frame_id, s.total_points, deque(s.stamps, maxlen=20))
                    for name, s in self.streams.items()}

    def shutdown(self):
        if self.node_started:
            import rospy
            rospy.signal_shutdown("gui closed")
