import tempfile
import unittest
from pathlib import Path

from mqtt_text_logger import MqttTextLogger


class MqttTextLoggerTests(unittest.TestCase):
    def test_appends_topic_and_complete_payload_to_txt(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = MqttTextLogger(directory)
            path = logger.append(
                'detection/surroundA2', {'camera': 'c1', '目标': 1})
            logger.append('detection/surroundA2', '{"camera":"c2"}', True)
            text = Path(path).read_text(encoding='utf-8')
            lines = text.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn('topic=detection/surroundA2', lines[0])
            self.assertIn('"camera":"c1"', lines[0])
            self.assertIn('"目标":1', lines[0])
            self.assertIn('retain=1', lines[1])
            self.assertEqual(logger.status()['count'], 2)
            self.assertTrue(logger.status()['filename'].endswith('.txt'))

    def test_disabled_logger_does_not_create_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'disabled'
            logger = MqttTextLogger(target, enabled=False)
            self.assertIsNone(logger.append('topic', {'value': 1}))
            self.assertFalse(target.exists())
            self.assertEqual(logger.status()['count'], 0)


if __name__ == '__main__':
    unittest.main()
