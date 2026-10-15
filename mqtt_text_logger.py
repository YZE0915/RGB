import json
import os
import threading
from datetime import datetime
from pathlib import Path


class MqttTextLogger:
    """Append successfully queued MQTT reports to a human-readable TXT file."""

    def __init__(self, directory, enabled=True, filename_prefix='mqtt_reports'):
        self.directory = Path(directory)
        self.enabled = bool(enabled)
        self.filename_prefix = str(filename_prefix or 'mqtt_reports').strip()
        self.lock = threading.Lock()
        self.count = 0
        self.path = None

    def _ensure_path(self):
        if self.path is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            self.path = self.directory / (
                f'{self.filename_prefix}_{stamp}_{os.getpid()}.txt')
        return self.path

    def append(self, topic, payload, retain=False):
        if not self.enabled:
            return None
        if not isinstance(payload, str):
            payload = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        payload = payload.replace('\r', '\\r').replace('\n', '\\n')
        timestamp = datetime.now().astimezone().isoformat(timespec='milliseconds')
        line = f'{timestamp} topic={topic} retain={int(bool(retain))} payload={payload}\n'
        with self.lock:
            path = self._ensure_path()
            with path.open('a', encoding='utf-8') as stream:
                stream.write(line)
            self.count += 1
            return str(path)

    def status(self):
        with self.lock:
            return {
                'enabled': self.enabled,
                'count': self.count,
                'path': str(self.path) if self.path else '',
                'filename': self.path.name if self.path else '',
            }
