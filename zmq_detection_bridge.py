"""ZMQ transport for optical detections, migrated from gimbal_controller."""

import json
import math
import threading
import time

import zmq


class ZmqDetectionBridge:
    """Publish OPTI target frames and receive JSON control commands."""

    def __init__(self, config, on_command=None, on_publish=None):
        self.config = config or {}
        pub_config = self.config.get('pub', {})
        sub_config = self.config.get('sub', self.config.get('cmd', {}))
        self.pub_host = str(pub_config.get('bind_host', '127.0.0.1')).strip()
        self.pub_port = int(pub_config.get('bind_port', 10002))
        self.sub_host = str(sub_config.get('connect_host', sub_config.get('host', '127.0.0.1'))).strip()
        self.sub_port = int(sub_config.get('connect_port', sub_config.get('port', 10001)))
        self.send_hz = max(float(self.config.get('send_hz', 1.0)), 0.1)
        self.send_interval = 1.0 / self.send_hz
        self.heartbeat_interval = max(float(self.config.get('heartbeat_interval_s', 1.0)), 0.1)
        self.id_gate_az_deg = max(float(self.config.get('id_gate_az_deg', 1.2)), 0.0001)
        self.id_gate_el_deg = max(float(self.config.get('id_gate_el_deg', 0.9)), 0.0001)
        self.id_max_age_s = max(float(self.config.get('id_max_age_s', 3.0)), 0.01)
        self.on_command = on_command
        self.on_publish = on_publish

        self.context = None
        self.pub_socket = None
        self.sub_socket = None
        self.pub_thread = None
        self.sub_thread = None
        self.stop_event = threading.Event()
        self.target_lock = threading.Lock()
        self.target_counter = 0
        self.angle_tracks = {}
        self.target_buffer = {}
        self.reporting_enabled = False
        self.send_failures = 0
        self.ready = False

    @property
    def pub_endpoint(self):
        return f'tcp://{self.pub_host}:{self.pub_port}'

    @property
    def sub_endpoint(self):
        return f'tcp://{self.sub_host}:{self.sub_port}'

    def start(self):
        if self.ready:
            return
        self.context = zmq.Context()
        try:
            self.pub_socket = self.context.socket(zmq.PUB)
            self.pub_socket.setsockopt(zmq.LINGER, 0)
            self.pub_socket.bind(self.pub_endpoint)

            self.sub_socket = self.context.socket(zmq.SUB)
            self.sub_socket.setsockopt(zmq.LINGER, 0)
            self.sub_socket.connect(self.sub_endpoint)
            self.sub_socket.setsockopt_string(zmq.SUBSCRIBE, '')
        except Exception:
            self._close_sockets()
            raise

        self.stop_event.clear()
        self.ready = True
        self.pub_thread = threading.Thread(target=self._send_loop, name='zmq-detection-pub', daemon=True)
        self.sub_thread = threading.Thread(target=self._command_loop, name='zmq-command-sub', daemon=True)
        self.pub_thread.start()
        self.sub_thread.start()
        print(f'[ZMQ] PUB bind {self.pub_endpoint}; send_hz={self.send_hz:g}', flush=True)
        print(f'[ZMQ] SUB connect {self.sub_endpoint}', flush=True)

    @staticmethod
    def _angle_difference_deg(first, second):
        return (float(first) - float(second) + 180.0) % 360.0 - 180.0

    def _assign_target_id_locked(self, azimuth, elevation, now):
        best_id = None
        best_score = None
        for track_id, track in list(self.angle_tracks.items()):
            if now - track['timestamp'] > self.id_max_age_s:
                del self.angle_tracks[track_id]
                self.target_buffer.pop(track_id, None)
                continue
            az_error = abs(self._angle_difference_deg(azimuth, track['az']))
            el_error = abs(float(elevation) - track['el'])
            if az_error <= self.id_gate_az_deg and el_error <= self.id_gate_el_deg:
                score = math.hypot(az_error / self.id_gate_az_deg, el_error / self.id_gate_el_deg)
                if best_score is None or score < best_score:
                    best_id = track_id
                    best_score = score
        if best_id is None:
            self.target_counter += 1
            best_id = self.target_counter
        self.angle_tracks[best_id] = {
            'az': float(azimuth), 'el': float(elevation), 'timestamp': now,
        }
        return best_id

    def publish_detections(self, detections):
        """Add the latest camera detections to the next OPTI frame."""
        now = time.time()
        with self.target_lock:
            if not self.reporting_enabled:
                return False
            for target in detections or []:
                azimuth = float(target['azimuth_deg']) % 360.0
                elevation = float(target['elevation_deg'])
                target_id = self._assign_target_id_locked(azimuth, elevation, now)
                self.target_buffer[target_id] = {
                    'timestamp': now,
                    'id': target_id,
                    'azi': round(azimuth, 2),
                    'ele': round(elevation, 2),
                    'cfd': round(float(target.get('confidence', 0.0)), 4),
                }
        return True

    def _clear_targets_locked(self):
        self.target_counter = 0
        self.angle_tracks.clear()
        self.target_buffer.clear()

    def start_reporting(self):
        with self.target_lock:
            if self.reporting_enabled:
                return False
            self._clear_targets_locked()
            self.reporting_enabled = True
        print('[ZMQ-CMD] reporting started; target IDs restart from 1', flush=True)
        return True

    def stop_reporting(self, reason='reset'):
        with self.target_lock:
            was_enabled = self.reporting_enabled
            self.reporting_enabled = False
            self._clear_targets_locked()
        print(f'[ZMQ-CMD] reporting stopped and target state cleared ({reason})', flush=True)
        return was_enabled

    def reset_targets(self):
        with self.target_lock:
            self._clear_targets_locked()
        print('[ZMQ-CMD] detection target state reset', flush=True)

    def _build_frame(self):
        with self.target_lock:
            if not self.reporting_enabled:
                return None
            targets = list(self.target_buffer.values())
            self.target_buffer.clear()
        return {
            'type': 'data',
            'sig_key': 'OPTI',
            'payload': {
                'frameType': 'OPTI',
                # Keep the legacy field spelling for protocol compatibility.
                'timestampe': time.time(),
                'count': len(targets),
                'tgtList': targets,
            },
        }

    def _send_loop(self):
        last_heartbeat = 0.0
        while not self.stop_event.is_set():
            try:
                now = time.monotonic()
                if now - last_heartbeat >= self.heartbeat_interval:
                    self.pub_socket.send_json({
                        'type': 'heartbeat',
                        'sig_key': 'OPTI',
                        'timestamp': time.time(),
                    })
                    last_heartbeat = now
                frame = self._build_frame()
                if frame is not None:
                    self.pub_socket.send_json(frame)
                    if self.on_publish is not None:
                        try:
                            self.on_publish(frame)
                        except Exception as exc:
                            print(f'[ZMQ-DATA] publish observer failed: {exc}', flush=True)
            except zmq.ZMQError as exc:
                if not self.stop_event.is_set():
                    self.send_failures += 1
                    print(f'[ZMQ-DATA] publish failed: {exc}', flush=True)
                    break
            except Exception as exc:
                self.send_failures += 1
                print(f'[ZMQ-DATA] publish failed: {exc}', flush=True)
            self.stop_event.wait(self.send_interval)

    @staticmethod
    def _decode_command(text):
        text = text.strip()
        if not text:
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            if ' ' not in text:
                raise
            value = json.loads(text.split(' ', 1)[1])
        return value if isinstance(value, dict) else None

    def _command_loop(self):
        poller = zmq.Poller()
        poller.register(self.sub_socket, zmq.POLLIN)
        while not self.stop_event.is_set():
            try:
                events = dict(poller.poll(200))
                if self.sub_socket not in events:
                    continue
                command = self._decode_command(self.sub_socket.recv_string())
                if command is None:
                    continue
                name = str(command.get('cmd', '')).strip().lower()
                print(f'[ZMQ-CMD] received command: {name or command}', flush=True)
                if name == 'start':
                    self.start_reporting()
                elif name == 'reset':
                    self.stop_reporting('reset')
                elif name == 'shutdown':
                    self.stop_reporting('shutdown')
                if self.on_command is not None:
                    self.on_command(command)
            except zmq.ZMQError as exc:
                if not self.stop_event.is_set():
                    print(f'[ZMQ-CMD] receive failed: {exc}', flush=True)
                break
            except Exception as exc:
                print(f'[ZMQ-CMD] invalid command: {exc}', flush=True)

    def _close_sockets(self):
        for sock in (self.sub_socket, self.pub_socket):
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
        self.sub_socket = None
        self.pub_socket = None
        if self.context is not None:
            try:
                self.context.term()
            except Exception:
                pass
        self.context = None

    def stop(self):
        if not self.ready and self.context is None:
            return
        self.ready = False
        with self.target_lock:
            self.reporting_enabled = False
            self._clear_targets_locked()
        self.stop_event.set()
        for thread in (self.pub_thread, self.sub_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._close_sockets()
        print('[ZMQ] stopped', flush=True)
