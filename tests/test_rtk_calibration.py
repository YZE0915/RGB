import math
import json
import tempfile
import time
import unittest
from pathlib import Path

from rtk_calibration import CalibrationManager, pixel_to_world_ray


def ray_to_angles(ray):
    azimuth = math.degrees(math.atan2(ray[0], ray[1])) % 360.0
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, ray[2]))))
    return azimuth, elevation


class RobustCalibrationFitTests(unittest.TestCase):
    def make_manager(self, output_path):
        role = {
            'role': 'c1',
            'azimuth_deg': 30.0,
            'elevation_deg': 5.0,
            'intrinsics': {
                'fx': 2394.940903,
                'fy': 2335.976487,
                'cx': 1024.0,
                'cy': 750.0,
                'width': 2048.0,
                'height': 1500.0,
            },
        }
        return CalibrationManager((22.0, 113.0, 10.0), [role], output_path)

    def test_center_pixel_points_along_installation_angle(self):
        intrinsics = {'fx': 1000, 'fy': 1000, 'cx': 500, 'cy': 400}
        ray = pixel_to_world_ray(500, 400, intrinsics, 90, 10)
        azimuth, elevation = ray_to_angles(ray)
        self.assertAlmostEqual(azimuth, 90.0, places=8)
        self.assertAlmostEqual(elevation, 10.0, places=8)

    def test_multi_point_fit_recovers_yaw_and_elevation_correction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'calibration.json'
            manager = self.make_manager(path)
            spec = manager.roles['c1']
            intrinsics = spec['intrinsics']
            expected_azimuth_correction = 7.25
            expected_elevation_correction = -3.5
            samples = []
            for x in (250.0, 1024.0, 1800.0):
                for y in (300.0, 750.0, 1200.0):
                    ray = pixel_to_world_ray(
                        x, y, intrinsics,
                        spec['azimuth_deg'] + expected_azimuth_correction,
                        spec['elevation_deg'] + expected_elevation_correction)
                    azimuth, elevation = ray_to_angles(ray)
                    samples.append({
                        'x': x,
                        'y': y,
                        'theoretical_azimuth': azimuth,
                        'theoretical_elevation': elevation,
                        'source': 'manual',
                    })
            manager.samples['c1'] = samples

            quality = manager.fit_quality('c1')
            self.assertTrue(quality['ready'])
            self.assertTrue(quality['coverage_good'])

            result = manager.fit('c1')
            self.assertTrue(result['success'])
            self.assertAlmostEqual(
                result['correction']['azimuth_deg'], expected_azimuth_correction, places=4)
            self.assertAlmostEqual(
                result['correction']['elevation_deg'], expected_elevation_correction, places=4)
            self.assertLess(result['mean_error_deg'], 0.0001)
            self.assertEqual(manager.correction('c1')['azimuth_deg'], 0.0)
            applied = manager.apply_fit('c1')
            self.assertAlmostEqual(applied['azimuth_deg'], expected_azimuth_correction, places=4)
            self.assertAlmostEqual(applied['elevation_deg'], expected_elevation_correction, places=4)
            self.assertTrue(path.exists())

    def test_fit_rejects_too_few_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = self.make_manager(Path(directory) / 'calibration.json')
            manager.samples['c1'] = [{
                'x': 1024.0,
                'y': 750.0,
                'theoretical_azimuth': 30.0,
                'theoretical_elevation': 5.0,
                'source': 'manual',
            }] * 5
            with self.assertRaisesRegex(ValueError, '至少需要 6 个有效点'):
                manager.fit('c1')

    def test_visual_measurement_works_without_rtk(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = self.make_manager(Path(directory) / 'calibration.json')
            manager.start('measure', 'c1')
            intrinsics = manager.roles['c1']['intrinsics']
            measurement = manager.measure_pixel('c1', 1024, 750, intrinsics)
            self.assertFalse(measurement['rtk_matched'])
            self.assertAlmostEqual(measurement['reported_azimuth'], 30.0, places=8)
            self.assertAlmostEqual(measurement['reported_elevation'], 5.0, places=8)
            with self.assertRaisesRegex(ValueError, 'No fresh RTK'):
                manager.add_pixel_sample('c1', 1024, 750, intrinsics)
            self.assertEqual(manager.fit_quality('c1')['sample_count'], 0)
            self.assertAlmostEqual(
                manager.status()['latest_visual']['reported_azimuth'], 30.0, places=8)

    def test_fresh_rtk_pairs_the_same_visual_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = self.make_manager(Path(directory) / 'calibration.json')
            manager.start('measure', 'c1')
            manager.update_rtk({
                'lat': 22.0001,
                'lon': 113.0001,
                'alt': 20.0,
                'timestamp': time.time(),
                'received_at': time.time(),
            })
            recorded = manager.add_pixel_sample(
                'c1', 1024, 750, manager.roles['c1']['intrinsics'])
            self.assertTrue(recorded['rtk_matched'])
            self.assertTrue(recorded['sample_recorded'])
            self.assertEqual(manager.fit_quality('c1')['sample_count'], 1)
            self.assertEqual(manager.correction('c1')['azimuth_deg'], 0.0)
            self.assertEqual(manager.correction('c1')['elevation_deg'], 0.0)
            self.assertEqual(manager.correction('c1')['samples'], 0)

    def test_status_exposes_base_correction_and_final_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = self.make_manager(Path(directory) / 'calibration.json')
            summary = manager.status()['orientation_by_role']['c1']
            self.assertEqual(summary['base_azimuth_deg'], 30.0)
            self.assertEqual(summary['base_elevation_deg'], 5.0)
            self.assertEqual(summary['final_azimuth_deg'], 30.0)
            self.assertEqual(summary['final_elevation_deg'], 5.0)
            self.assertEqual(summary['state'], 'not_calibrated')

    def test_all_cameras_share_main_device_theoretical_angle(self):
        with tempfile.TemporaryDirectory() as directory:
            roles = [
                {'role': 'c1', 'location': {'latitude_deg': 1, 'longitude_deg': 2}},
                {'role': 'c2', 'location': {'latitude_deg': 40, 'longitude_deg': 120}},
            ]
            manager = CalibrationManager(
                (22.0, 113.0, 10.0), roles,
                Path(directory) / 'calibration.json')
            results = manager.update_rtk({
                'lat': 22.0001, 'lon': 113.0002, 'alt': 20.0,
                'timestamp': time.time(), 'received_at': time.time(),
            })
            self.assertEqual(results['c1']['azimuth_deg'], results['c2']['azimuth_deg'])
            self.assertEqual(results['c1']['elevation_deg'], results['c2']['elevation_deg'])
            self.assertEqual(manager.status()['device_observer'], [22.0, 113.0, 10.0])

    def test_camera_center_theory_is_separate_from_main_device_theory(self):
        with tempfile.TemporaryDirectory() as directory:
            roles = [
                {'role': 'c1', 'location': {
                    'latitude_deg': 22.0, 'longitude_deg': 113.0, 'altitude_m': 10}},
                {'role': 'c2', 'location': {
                    'latitude_deg': 22.001, 'longitude_deg': 113.001, 'altitude_m': 10}},
            ]
            manager = CalibrationManager(
                (22.002, 113.002, 10.0), roles,
                Path(directory) / 'calibration.json')
            now = time.time()
            manager.update_rtk({
                'lat': 22.0002, 'lon': 113.0003, 'alt': 20.0,
                'timestamp': now, 'received_at': now,
            })
            status = manager.status()
            self.assertEqual(
                status['latest_rtk_by_role']['c1']['azimuth_deg'],
                status['latest_rtk_by_role']['c2']['azimuth_deg'])
            self.assertNotEqual(
                status['latest_camera_rtk_by_role']['c1']['azimuth_deg'],
                status['latest_camera_rtk_by_role']['c2']['azimuth_deg'])

    def test_center_capture_and_manual_error_are_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'calibration.json'
            manager = self.make_manager(path)
            # A legacy per-camera origin may still exist in old configurations;
            # center capture must ignore it and use the shared device origin.
            manager.set_observer('c1', 22.01, 113.01, 30.0)
            manager.set_device_heading(20.0)
            now = time.time()
            manager.update_rtk({
                'lat': 22.0001, 'lon': 113.0001, 'alt': 20.0,
                'timestamp': now, 'received_at': now,
            })
            device_theory = manager.status()['latest_rtk_by_role']['c1']
            center = manager.capture_center_orientation('c1')
            self.assertAlmostEqual(
                (center['fixed_azimuth_deg'] + 20.0) % 360.0,
                device_theory['azimuth_deg'])
            self.assertEqual(center['device_location'], [22.0, 113.0, 10.0])
            orientation = manager.camera_orientation('c1')
            self.assertAlmostEqual(orientation['azimuth_deg'], device_theory['azimuth_deg'])
            self.assertAlmostEqual(orientation['elevation_deg'], device_theory['elevation_deg'])

            correction = manager.apply_manual_error('c1', 2.5, -1.0)
            self.assertAlmostEqual(correction['azimuth_deg'], -2.5)
            self.assertAlmostEqual(correction['elevation_deg'], 1.0)
            corrected = manager.camera_orientation('c1')
            self.assertAlmostEqual(
                corrected['azimuth_deg'], (device_theory['azimuth_deg'] - 2.5) % 360.0)
            self.assertAlmostEqual(
                corrected['elevation_deg'], device_theory['elevation_deg'] + 1.0)

            reloaded = self.make_manager(path)
            self.assertAlmostEqual(reloaded.device_heading_deg, 20.0)
            self.assertAlmostEqual(
                reloaded.manual_corrections['c1']['azimuth_deg'], -2.5)
            self.assertEqual(len(reloaded.manual_correction_history['c1']), 1)

    def test_matched_mouse_and_yolo_errors_are_appended_to_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = self.make_manager(root / 'calibration.json')
            manager.error_log_dir = root / 'errors'
            manager.update_rtk({
                'lat': 22.0001, 'lon': 113.0001, 'alt': 20.0,
                'timestamp': time.time(), 'received_at': time.time(),
            })
            intrinsics = manager.roles['c1']['intrinsics']
            manager.measure_pixel('c1', 1024, 750, intrinsics, 'manual')
            manager.measure_pixel('c1', 1100, 700, intrinsics, 'auto')
            status = manager.status()
            self.assertEqual(status['error_log']['count'], 2)
            self.assertEqual(len(status['error_history_by_role']['c1']), 2)
            filename, body = manager.error_log_snapshot()
            self.assertTrue(filename.endswith('.jsonl'))
            records = [json.loads(line) for line in body.decode().splitlines()]
            self.assertEqual([item['source'] for item in records], ['manual', 'auto'])
            self.assertIn('theoretical_azimuth', records[0])
            self.assertIn('azimuth_error_deg', records[0])
            self.assertEqual(records[0]['device_latitude'], 22.0)


if __name__ == '__main__':
    unittest.main()
