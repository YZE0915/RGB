"""RTK-based camera yaw/pitch calibration with robust sample aggregation."""
import json
import math
import threading
import time
from pathlib import Path

import numpy as np


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    """WGS84 geodetic coordinates to ECEF metres."""
    a = 6378137.0
    e2 = 6.69437999014e-3
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    n = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * math.cos(lon)
    y = (n + alt_m) * cos_lat * math.sin(lon)
    z = (n * (1.0 - e2) + alt_m) * sin_lat
    return x, y, z


def rtk_to_angle(observer, target):
    """Return north-zero clockwise azimuth, elevation and distances."""
    obs_lat, obs_lon, obs_alt = map(float, observer)
    lat, lon, alt = map(float, target)
    ox, oy, oz = geodetic_to_ecef(obs_lat, obs_lon, obs_alt)
    tx, ty, tz = geodetic_to_ecef(lat, lon, alt)
    dx, dy, dz = tx - ox, ty - oy, tz - oz
    lat_r, lon_r = math.radians(obs_lat), math.radians(obs_lon)
    east = -math.sin(lon_r) * dx + math.cos(lon_r) * dy
    north = (-math.sin(lat_r) * math.cos(lon_r) * dx
             - math.sin(lat_r) * math.sin(lon_r) * dy + math.cos(lat_r) * dz)
    up = (math.cos(lat_r) * math.cos(lon_r) * dx
          + math.cos(lat_r) * math.sin(lon_r) * dy + math.sin(lat_r) * dz)
    horizontal = math.hypot(east, north)
    distance = math.hypot(horizontal, up)
    azimuth = math.degrees(math.atan2(east, north)) % 360.0
    elevation = math.degrees(math.atan2(up, horizontal))
    return azimuth, elevation, distance, horizontal


def extract_rtk_points(payload):
    data = payload.get('data', payload) if isinstance(payload, dict) else {}
    items = data.get('drone_info') if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = [data] if isinstance(data, dict) else []
    points = []
    for item in items:
        lat = item.get('latitude', item.get('lat'))
        lon = item.get('longitude', item.get('lon'))
        alt = item.get('height', item.get('alt', item.get('h')))
        if lat is None or lon is None or alt is None:
            continue
        timestamp = item.get('timestamp', item.get('radarChangeTime',
                             payload.get('timestamp', payload.get('sysTimestamp', time.time()))))
        points.append({'timestamp': timestamp, 'lat': float(lat), 'lon': float(lon),
                       'alt': float(alt), 'received_at': time.time()})
    return points


def angle_delta(first, second):
    return (float(first) - float(second) + 180.0) % 360.0 - 180.0


def circular_mean_deg(values):
    if not values:
        return 0.0
    x = sum(math.cos(math.radians(v)) for v in values)
    y = sum(math.sin(math.radians(v)) for v in values)
    return math.degrees(math.atan2(y, x)) % 360.0


def angle_to_ray(azimuth_deg, elevation_deg):
    """Convert north-zero clockwise azimuth/elevation to an ENU unit ray."""
    azimuth = math.radians(float(azimuth_deg))
    elevation = math.radians(float(elevation_deg))
    cos_elevation = math.cos(elevation)
    return (
        cos_elevation * math.sin(azimuth),
        cos_elevation * math.cos(azimuth),
        math.sin(elevation),
    )


def ray_to_angles(ray):
    """Convert an ENU ray to north-zero clockwise azimuth/elevation."""
    norm = math.sqrt(sum(float(value) * float(value) for value in ray))
    if norm <= 1e-12:
        raise ValueError('Ray length must be positive')
    east, north, up = (float(value) / norm for value in ray)
    azimuth = math.degrees(math.atan2(east, north)) % 360.0
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, up))))
    return azimuth, elevation


def pixel_to_world_ray(x, y, intrinsics, azimuth_deg, elevation_deg, roll_deg=0.0):
    """Project one image pixel into ENU using the camera installation angles."""
    fx, fy = float(intrinsics['fx']), float(intrinsics['fy'])
    cx, cy = float(intrinsics['cx']), float(intrinsics['cy'])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError('Camera intrinsics fx/fy must be positive')
    camera_x = (float(x) - cx) / fx
    camera_y = (float(y) - cy) / fy
    camera_z = 1.0
    camera_norm = math.sqrt(camera_x * camera_x + camera_y * camera_y + 1.0)
    camera_x, camera_y, camera_z = (
        camera_x / camera_norm, camera_y / camera_norm, camera_z / camera_norm)

    azimuth = math.radians(float(azimuth_deg))
    elevation = math.radians(float(elevation_deg))
    forward = (
        math.cos(elevation) * math.sin(azimuth),
        math.cos(elevation) * math.cos(azimuth),
        math.sin(elevation),
    )
    right0 = (math.cos(azimuth), -math.sin(azimuth), 0.0)
    up0 = (
        -math.sin(elevation) * math.sin(azimuth),
        -math.sin(elevation) * math.cos(azimuth),
        math.cos(elevation),
    )
    roll = math.radians(float(roll_deg))
    right = tuple(math.cos(roll) * r + math.sin(roll) * u
                  for r, u in zip(right0, up0))
    up = tuple(-math.sin(roll) * r + math.cos(roll) * u
               for r, u in zip(right0, up0))
    ray = tuple(camera_z * f + camera_x * r - camera_y * u
                for f, r, u in zip(forward, right, up))
    norm = math.sqrt(sum(value * value for value in ray))
    return tuple(value / norm for value in ray)


def angular_error_deg(first, second):
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(first, second))))
    return math.degrees(math.acos(dot))


def robust_least_squares(residual, initial, lower, upper, max_iterations=300,
                         f_scale=0.01):
    """Small bounded soft-L1 solver for the two camera installation angles.

    This keeps the robust fitting behaviour used by the standalone tool without
    adding SciPy to the RGB runtime environment.
    """
    values = np.clip(np.asarray(initial, dtype=float), lower, upper)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    damping = 1e-3
    evaluations = 0

    def evaluate(point):
        nonlocal evaluations
        evaluations += 1
        return np.asarray(residual(point), dtype=float)

    def soft_l1_cost(errors):
        scaled = errors / f_scale
        return float(f_scale * f_scale * np.sum(np.sqrt(1.0 + scaled * scaled) - 1.0))

    errors = evaluate(values)
    cost = soft_l1_cost(errors)
    success = False
    message = 'maximum iterations reached'
    for _ in range(max_iterations):
        scaled = errors / f_scale
        sqrt_weight = np.power(1.0 + scaled * scaled, -0.25)
        jacobian = np.empty((errors.size, values.size), dtype=float)
        for index in range(values.size):
            step = max(1e-5, abs(values[index]) * 1e-6)
            shifted = values.copy()
            shifted[index] = min(upper[index], values[index] + step)
            actual_step = shifted[index] - values[index]
            if actual_step <= 1e-12:
                shifted[index] = max(lower[index], values[index] - step)
                actual_step = shifted[index] - values[index]
            jacobian[:, index] = (evaluate(shifted) - errors) / actual_step
        weighted_jacobian = jacobian * sqrt_weight[:, None]
        weighted_errors = errors * sqrt_weight
        normal = weighted_jacobian.T @ weighted_jacobian
        gradient = weighted_jacobian.T @ weighted_errors
        try:
            delta = np.linalg.solve(normal + damping * np.eye(values.size), -gradient)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(
                normal + damping * np.eye(values.size), -gradient, rcond=None)[0]
        candidate = np.clip(values + delta, lower, upper)
        candidate_errors = evaluate(candidate)
        candidate_cost = soft_l1_cost(candidate_errors)
        if candidate_cost < cost:
            improvement = cost - candidate_cost
            values, errors, cost = candidate, candidate_errors, candidate_cost
            damping = max(1e-9, damping / 3.0)
            if np.linalg.norm(delta) < 1e-7 or improvement < 1e-12:
                success = True
                message = 'converged'
                break
        else:
            damping = min(1e12, damping * 10.0)
            if damping >= 1e11:
                success = True
                message = 'converged at damping limit'
                break
    return {'x': values, 'success': success, 'message': message,
            'cost': cost, 'nfev': evaluations}


class CalibrationManager:
    def __init__(self, observer, roles, output_path, min_samples=5, max_rtk_age_s=1.5,
                 error_log_dir=None, device_heading_deg=0.0):
        default_observer = tuple(map(float, observer))
        self.device_observer = default_observer
        self.device_heading_deg = float(device_heading_deg) % 360.0
        self.roles = {str(r['role']): r for r in roles}
        self.observers = {}
        for role, spec in self.roles.items():
            location = spec.get('location', {})
            self.observers[role] = (
                float(location.get('latitude_deg', default_observer[0])),
                float(location.get('longitude_deg', default_observer[1])),
                float(location.get('altitude_m', default_observer[2])),
            )
        self.output_path = Path(output_path)
        self.min_samples = max(3, int(min_samples))
        self.max_rtk_age_s = max(0.1, float(max_rtk_age_s))
        self.lock = threading.Lock()
        self.active = False
        self.mode = 'manual'
        self.selected_role = next(iter(self.roles), '')
        self.latest_rtk = None
        self.latest_rtk_by_role = {}
        self.latest_camera_rtk_by_role = {}
        self.rtk_history = {role: [] for role in self.roles}
        self.camera_rtk_history = {role: [] for role in self.roles}
        self.samples = {role: [] for role in self.roles}
        self.corrections = {role: {'azimuth_deg': 0.0, 'elevation_deg': 0.0,
                                   'samples': 0} for role in self.roles}
        self.manual_corrections = {role: {'azimuth_deg': 0.0, 'elevation_deg': 0.0,
                                          'adjustments': 0} for role in self.roles}
        self.manual_correction_history = {role: [] for role in self.roles}
        self.center_calibrations = {role: None for role in self.roles}
        self.fit_results = {role: None for role in self.roles}
        self.latest_visual_by_role = {}
        self.latest_visual_by_source = {role: {} for role in self.roles}
        self.last_auto_sample = {}
        self.error_log_dir = Path(error_log_dir or self.output_path.parent / 'rtk_error_logs')
        self.error_log_lock = threading.Lock()
        self.error_log_count = 0
        self.error_log_path = None
        self.latest_error = None
        self.error_history = {role: [] for role in self.roles}
        self.load()

    def load(self):
        try:
            data = json.loads(self.output_path.read_text(encoding='utf-8'))
            saved_heading = data.get('device_heading_deg')
            if saved_heading is not None and math.isfinite(float(saved_heading)):
                self.device_heading_deg = float(saved_heading) % 360.0
            saved_observers = data.get('observers', {})
            for role in self.observers:
                value = saved_observers.get(role)
                if isinstance(value, (list, tuple)) and len(value) >= 3:
                    self.observers[role] = tuple(map(float, value[:3]))
            saved = data.get('corrections', {})
            for role in self.corrections:
                if role in saved:
                    self.corrections[role].update(saved[role])
            manual = data.get('manual_corrections', {})
            for role in self.manual_corrections:
                if isinstance(manual.get(role), dict):
                    self.manual_corrections[role].update(manual[role])
            manual_history = data.get('manual_correction_history', {})
            for role in self.manual_correction_history:
                values = manual_history.get(role, [])
                if isinstance(values, list):
                    self.manual_correction_history[role] = [
                        item for item in values if isinstance(item, dict)][-500:]
            history = data.get('measurement_history', {})
            for role in self.samples:
                values = history.get(role, [])
                if isinstance(values, list):
                    self.samples[role] = [x for x in values if isinstance(x, dict)][-500:]
            fit_results = data.get('fit_results', {})
            for role in self.fit_results:
                if isinstance(fit_results.get(role), dict):
                    self.fit_results[role] = fit_results[role]
            centers = data.get('center_calibrations', {})
            for role in self.center_calibrations:
                if isinstance(centers.get(role), dict):
                    self.center_calibrations[role] = centers[role]
                    self.roles[role]['azimuth_deg'] = float(
                        centers[role].get('fixed_azimuth_deg',
                                          self.roles[role].get('azimuth_deg', 0.0)))
                    self.roles[role]['elevation_deg'] = float(
                        centers[role].get('fixed_elevation_deg',
                                          self.roles[role].get('elevation_deg', 0.0)))
        except (OSError, ValueError, TypeError):
            pass

    def save(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.output_path.with_suffix('.tmp')
        temp.write_text(json.dumps({'device_observer': self.device_observer,
                                    'device_heading_deg': self.device_heading_deg,
                                    'observers': self.observers, 'updated_at': time.time(),
                                    'error_definition': 'reported_angle_minus_rtk_angle_deg',
                                    'corrections': self.corrections,
                                    'manual_corrections': self.manual_corrections,
                                    'manual_correction_history': self.manual_correction_history,
                                    'measurement_history': self.samples,
                                    'fit_results': self.fit_results,
                                    'center_calibrations': self.center_calibrations},
                                   ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(self.output_path)

    def update_rtk(self, point):
        by_role = {}
        observer = self.device_observer
        if abs(observer[0]) >= 1e-12 or abs(observer[1]) >= 1e-12:
            az, el, distance, horizontal = rtk_to_angle(
                observer, (point['lat'], point['lon'], point['alt']))
            theoretical = dict(
                point, azimuth_deg=az, elevation_deg=el,
                distance_m=distance, horizontal_m=horizontal,
                origin_lat=observer[0], origin_lon=observer[1], origin_alt=observer[2],
                origin_type='main_device',
            )
            by_role = {role: dict(theoretical) for role in self.roles}

        camera_by_role = {}
        for role, camera_observer in self.observers.items():
            if abs(camera_observer[0]) < 1e-12 and abs(camera_observer[1]) < 1e-12:
                continue
            az, el, distance, horizontal = rtk_to_angle(
                camera_observer, (point['lat'], point['lon'], point['alt']))
            camera_by_role[role] = dict(
                point, azimuth_deg=az, elevation_deg=el,
                distance_m=distance, horizontal_m=horizontal,
                origin_lat=camera_observer[0], origin_lon=camera_observer[1],
                origin_alt=camera_observer[2], origin_type='camera',
            )
        with self.lock:
            self.latest_rtk = dict(point)
            self.latest_rtk_by_role = by_role
            self.latest_camera_rtk_by_role = camera_by_role
            for role, result in by_role.items():
                self.rtk_history[role].append(dict(result))
                if len(self.rtk_history[role]) > 1000:
                    self.rtk_history[role] = self.rtk_history[role][-1000:]
            for role, result in camera_by_role.items():
                self.camera_rtk_history[role].append(dict(result))
                if len(self.camera_rtk_history[role]) > 1000:
                    self.camera_rtk_history[role] = self.camera_rtk_history[role][-1000:]
        if not by_role and not camera_by_role:
            raise ValueError('主设备和相机经纬高均未配置')
        return by_role or camera_by_role

    def set_device_heading(self, heading_deg):
        heading = float(heading_deg)
        if not math.isfinite(heading):
            raise ValueError('整体设备航向角必须是有效数字')
        with self.lock:
            self.device_heading_deg = heading % 360.0
        self.save()
        return self.device_heading_deg

    def capture_center_orientation(self, role):
        """Step 1: save a camera-relative optical axis from the shared device origin."""
        role = str(role)
        with self.lock:
            if role not in self.roles:
                raise ValueError(f'未知的标定相机：{role}')
            rtk = dict(self.latest_rtk_by_role.get(role, {})) or None
            if rtk is None or time.time() - float(rtk.get('received_at', 0.0)) > self.max_rtk_age_s:
                raise ValueError('没有新鲜 RTK；请先保存整体设备经纬高')
            fixed_azimuth = (
                float(rtk['azimuth_deg']) - self.device_heading_deg) % 360.0
            fixed_elevation = float(rtk['elevation_deg'])
            self.roles[role]['azimuth_deg'] = fixed_azimuth
            self.roles[role]['elevation_deg'] = fixed_elevation
            self.corrections[role] = {
                'azimuth_deg': 0.0, 'elevation_deg': 0.0, 'samples': 0}
            self.manual_corrections[role] = {
                'azimuth_deg': 0.0, 'elevation_deg': 0.0, 'adjustments': 0}
            self.manual_correction_history[role] = []
            self.fit_results[role] = None
            result = {
                'role': role, 'calibrated_at': time.time(),
                'device_heading_deg': self.device_heading_deg,
                'fixed_azimuth_deg': fixed_azimuth,
                'fixed_elevation_deg': fixed_elevation,
                'theoretical_azimuth_deg': float(rtk['azimuth_deg']),
                'theoretical_elevation_deg': float(rtk['elevation_deg']),
                'rtk_timestamp': rtk.get('timestamp'),
                'rtk_received_at': rtk.get('received_at'),
                'device_location': [rtk.get('origin_lat'), rtk.get('origin_lon'),
                                    rtk.get('origin_alt')],
                'drone_location': [rtk.get('lat'), rtk.get('lon'), rtk.get('alt')],
            }
            self.center_calibrations[role] = result
        self.save()
        return result

    def apply_manual_error(self, role, azimuth_error_deg, elevation_error_deg):
        """Step 2: apply the negative of a measured actual-minus-theory error."""
        role = str(role)
        az_error = float(azimuth_error_deg)
        el_error = float(elevation_error_deg)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        if not math.isfinite(az_error) or not math.isfinite(el_error):
            raise ValueError('输入误差必须是有效数字')
        with self.lock:
            current = self.manual_corrections[role]
            before = dict(current)
            current['azimuth_deg'] = angle_delta(
                float(current.get('azimuth_deg', 0.0)) - az_error, 0.0)
            current['elevation_deg'] = (
                float(current.get('elevation_deg', 0.0)) - el_error)
            current['adjustments'] = int(current.get('adjustments', 0)) + 1
            record = {
                'timestamp': time.time(), 'role': role,
                'input_azimuth_error_deg': az_error,
                'input_elevation_error_deg': el_error,
                'applied_azimuth_delta_deg': -az_error,
                'applied_elevation_delta_deg': -el_error,
                'before': before, 'after': dict(current),
            }
            self.manual_correction_history[role].append(record)
            if len(self.manual_correction_history[role]) > 500:
                self.manual_correction_history[role] = (
                    self.manual_correction_history[role][-500:])
            result = dict(current)
        self.save()
        return result

    def set_device_observer(self, latitude_deg, longitude_deg, altitude_m):
        """Set the shared main-device origin used for every theoretical angle."""
        observer = (float(latitude_deg), float(longitude_deg), float(altitude_m))
        if not (-90 <= observer[0] <= 90 and -180 <= observer[1] <= 180):
            raise ValueError('主设备纬度或经度超出有效范围')
        if abs(observer[0]) < 1e-12 and abs(observer[1]) < 1e-12:
            raise ValueError('主设备纬度和经度不能同时为 0')
        with self.lock:
            self.device_observer = observer
            self.latest_rtk_by_role = {}
        self.save()
        return observer

    def set_observer(self, role, latitude_deg, longitude_deg, altitude_m):
        role = str(role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        observer = (float(latitude_deg), float(longitude_deg), float(altitude_m))
        if not (-90 <= observer[0] <= 90 and -180 <= observer[1] <= 180):
            raise ValueError('相机纬度或经度超出有效范围')
        if abs(observer[0]) < 1e-12 and abs(observer[1]) < 1e-12:
            raise ValueError('相机纬度和经度不能同时为 0')
        with self.lock:
            self.observers[role] = observer
            self.latest_camera_rtk_by_role.pop(role, None)
        return observer

    def start(self, mode, role=None):
        if mode not in ('manual', 'auto', 'measure'):
            raise ValueError('Calibration mode must be manual, auto or measure')
        role = str(role or self.selected_role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        observer = self.device_observer
        if mode == 'auto' and abs(observer[0]) < 1e-12 and abs(observer[1]) < 1e-12:
            raise ValueError('请先填写并保存主设备的纬度和经度')
        with self.lock:
            self.mode, self.active, self.selected_role = mode, True, role
            if mode != 'measure':
                self.samples[role] = []
                self.fit_results[role] = None
            self.last_auto_sample.pop(role, None)

    def stop(self):
        with self.lock:
            self.active = False
        self.save()

    def reset(self):
        with self.lock:
            self.active = False
            self.samples = {role: [] for role in self.roles}
            self.corrections = {role: {'azimuth_deg': 0.0, 'elevation_deg': 0.0,
                                       'samples': 0} for role in self.roles}
            self.manual_corrections = {
                role: {'azimuth_deg': 0.0, 'elevation_deg': 0.0, 'adjustments': 0}
                for role in self.roles}
            self.manual_correction_history = {role: [] for role in self.roles}
            self.fit_results = {role: None for role in self.roles}
            self.latest_visual_by_role = {}
            self.latest_visual_by_source = {role: {} for role in self.roles}
        self.save()

    def measure_pixel(self, role, x, y, intrinsics, source='manual', save_error=True):
        """Calculate visual angles without requiring calibration mode or RTK."""
        role = str(role)
        with self.lock:
            if role not in self.roles:
                raise ValueError(f'未知的标定相机：{role}')
            spec = self.roles[role]
            applied = dict(self.corrections.get(role, {}))
            manual = dict(self.manual_corrections.get(role, {}))
            rtk = dict(self.latest_rtk_by_role.get(role, {})) or None
        fx, fy = float(intrinsics['fx']), float(intrinsics['fy'])
        cx, cy = float(intrinsics['cx']), float(intrinsics['cy'])
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError('Camera intrinsics fx/fy must be positive')
        rel_az = math.degrees(math.atan2(float(x) - cx, fx))
        rel_el = math.degrees(math.atan2(cy - float(y), fy))
        base_az = (float(spec.get('azimuth_deg', 0.0)) + self.device_heading_deg
                   + float(manual.get('azimuth_deg', 0.0)))
        base_el = (float(spec.get('elevation_deg', 0.0))
                   + float(manual.get('elevation_deg', 0.0)))
        roll = float(spec.get('roll_deg', spec.get('roll', 0.0)))
        reported_ray = pixel_to_world_ray(
            x, y, intrinsics,
            base_az + float(applied.get('azimuth_deg', 0.0)),
            base_el + float(applied.get('elevation_deg', 0.0)), roll)
        reported_az, reported_el = ray_to_angles(reported_ray)
        measurement = {
            'role': role,
            'x': float(x), 'y': float(y), 'source': source, 'timestamp': time.time(),
            'relative_azimuth': rel_az,
            'relative_elevation': rel_el,
            'reported_azimuth': reported_az,
            'reported_elevation': reported_el,
            'applied_azimuth_correction': float(applied.get('azimuth_deg', 0.0)),
            'applied_elevation_correction': float(applied.get('elevation_deg', 0.0)),
            'manual_azimuth_correction': float(manual.get('azimuth_deg', 0.0)),
            'manual_elevation_correction': float(manual.get('elevation_deg', 0.0)),
            'device_heading_deg': self.device_heading_deg,
            'rtk_matched': False,
            'sample_recorded': False,
        }
        if rtk is not None and time.time() - float(rtk.get('received_at', 0.0)) <= self.max_rtk_age_s:
            measurement.update({
                'rtk_matched': True,
                'theoretical_azimuth': rtk['azimuth_deg'],
                'theoretical_elevation': rtk['elevation_deg'],
                'azimuth_error_deg': angle_delta(reported_az, rtk['azimuth_deg']),
                'elevation_error_deg': reported_el - rtk['elevation_deg'],
                'rtk_received_at': rtk.get('received_at'),
                'rtk_timestamp': rtk.get('timestamp'),
                'drone_latitude': rtk.get('lat'),
                'drone_longitude': rtk.get('lon'),
                'drone_altitude': rtk.get('alt'),
                'device_latitude': self.device_observer[0],
                'device_longitude': self.device_observer[1],
                'device_altitude': self.device_observer[2],
            })
        with self.lock:
            self.latest_visual_by_role[role] = dict(measurement)
            self.latest_visual_by_source.setdefault(role, {})[source] = dict(measurement)
        if measurement['rtk_matched'] and save_error:
            self.append_error(measurement)
        return measurement

    def append_error(self, measurement):
        """Append every RTK-matched actual/theoretical comparison to JSONL."""
        record = json.loads(json.dumps(measurement))
        record['saved_at'] = time.time()
        record['error_definition'] = 'actual_reported_minus_theoretical_rtk_deg'
        with self.error_log_lock:
            if self.error_log_path is None:
                self.error_log_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime('%Y%m%d_%H%M%S')
                self.error_log_path = self.error_log_dir / (
                    f'rtk_angle_errors_{stamp}_{threading.get_native_id()}.jsonl')
            with self.error_log_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
            self.error_log_count += 1
            self.latest_error = record
        with self.lock:
            history = self.error_history.setdefault(record['role'], [])
            history.append(record)
            if len(history) > 500:
                self.error_history[record['role']] = history[-500:]

    def error_log_status(self):
        with self.error_log_lock:
            return {
                'count': self.error_log_count,
                'path': str(self.error_log_path) if self.error_log_path else '',
                'filename': self.error_log_path.name if self.error_log_path else '',
                'latest': json.loads(json.dumps(self.latest_error)),
            }

    def error_log_snapshot(self):
        with self.error_log_lock:
            if self.error_log_path is None or not self.error_log_path.is_file():
                return '', b''
            return self.error_log_path.name, self.error_log_path.read_bytes()

    def add_pixel_sample(self, role, x, y, intrinsics, source='manual'):
        # The UI/detection path has already saved this comparison via measure_pixel.
        # Recalculation here is only for constructing the calibration sample.
        measurement = self.measure_pixel(
            role, x, y, intrinsics, source, save_error=False)
        role = measurement['role']
        with self.lock:
            if not self.active or role not in self.roles:
                raise ValueError('Calibration is not active for this camera')
            if role != self.selected_role:
                raise ValueError(f'Please calibrate selected camera {self.selected_role}')
            if source == 'auto' and self.mode != 'auto':
                return False
            rtk = dict(self.latest_rtk_by_role.get(role, {})) or None
            if rtk is None or time.time() - rtk['received_at'] > self.max_rtk_age_s:
                raise ValueError('No fresh RTK point is available')
            if source == 'auto' and time.monotonic() - self.last_auto_sample.get(role, 0) < 0.25:
                return False
            fx, fy = float(intrinsics['fx']), float(intrinsics['fy'])
            cx, cy = float(intrinsics['cx']), float(intrinsics['cy'])
            rel_az = float(measurement['relative_azimuth'])
            rel_el = float(measurement['relative_elevation'])
            manual = dict(self.manual_corrections.get(role, {}))
            base_az = (float(self.roles[role].get('azimuth_deg', 0.0))
                       + self.device_heading_deg
                       + float(manual.get('azimuth_deg', 0.0)))
            base_el = (float(self.roles[role].get('elevation_deg', 0.0))
                       + float(manual.get('elevation_deg', 0.0)))
            applied = dict(self.corrections.get(role, {}))
            reported_az = float(measurement['reported_azimuth'])
            reported_el = float(measurement['reported_elevation'])
            sample = {
                'azimuth_correction': angle_delta(rtk['azimuth_deg'], base_az + rel_az),
                'elevation_correction': rtk['elevation_deg'] - (base_el + rel_el),
                'theoretical_azimuth': rtk['azimuth_deg'],
                'theoretical_elevation': rtk['elevation_deg'],
                'reported_azimuth': reported_az,
                'reported_elevation': reported_el,
                'azimuth_error_deg': angle_delta(reported_az, rtk['azimuth_deg']),
                'elevation_error_deg': reported_el - rtk['elevation_deg'],
                'relative_azimuth': rel_az,
                'relative_elevation': rel_el,
                'applied_azimuth_correction': float(applied.get('azimuth_deg', 0.0)),
                'applied_elevation_correction': float(applied.get('elevation_deg', 0.0)),
                'manual_azimuth_correction': float(manual.get('azimuth_deg', 0.0)),
                'manual_elevation_correction': float(manual.get('elevation_deg', 0.0)),
                'device_heading_deg': self.device_heading_deg,
                'rtk_received_at': rtk.get('received_at'),
                'rtk_timestamp': rtk.get('timestamp'),
                'x': float(x), 'y': float(y), 'source': source, 'timestamp': time.time(),
                'image_width': float(intrinsics.get('width', 2.0 * cx)),
                'image_height': float(intrinsics.get('height', 2.0 * cy)),
            }
            self.samples[role].append(sample)
            if len(self.samples[role]) > 500:
                self.samples[role] = self.samples[role][-500:]
            self.last_auto_sample[role] = time.monotonic()
            self.latest_visual_by_role[role] = {
                **measurement,
                'rtk_matched': True,
                'sample_recorded': True,
                'theoretical_azimuth': rtk['azimuth_deg'],
                'theoretical_elevation': rtk['elevation_deg'],
                'azimuth_error_deg': sample['azimuth_error_deg'],
                'elevation_error_deg': sample['elevation_error_deg'],
                'rtk_received_at': rtk.get('received_at'),
            }
            self.latest_visual_by_source.setdefault(role, {})[source] = dict(
                self.latest_visual_by_role[role])
            recorded_measurement = dict(self.latest_visual_by_role[role])
        self.save()
        return recorded_measurement

    def fit_quality(self, role):
        """Return sample count/coverage guidance modelled after tools/color_click_calib."""
        role = str(role)
        with self.lock:
            samples = list(self.samples.get(role, []))
            spec = self.roles.get(role, {})
        intrinsics = spec.get('intrinsics', {})
        width = float(intrinsics.get('width', 2.0 * float(intrinsics.get('cx', 0.0))))
        height = float(intrinsics.get('height', 2.0 * float(intrinsics.get('cy', 0.0))))
        valid = [sample for sample in samples
                 if all(key in sample for key in ('x', 'y', 'theoretical_azimuth',
                                                   'theoretical_elevation'))]
        if valid and width > 0.0 and height > 0.0:
            horizontal = (max(float(s['x']) for s in valid)
                          - min(float(s['x']) for s in valid)) / width
            vertical = (max(float(s['y']) for s in valid)
                        - min(float(s['y']) for s in valid)) / height
        else:
            horizontal = vertical = 0.0
        warnings = []
        if len(valid) < 6:
            warnings.append(f'至少需要 6 个有效点，当前 {len(valid)} 个')
        if horizontal < 0.35:
            warnings.append(f'水平覆盖建议达到 35%，当前 {horizontal * 100.0:.1f}%')
        if vertical < 0.20:
            warnings.append(f'垂直覆盖建议达到 20%，当前 {vertical * 100.0:.1f}%')
        return {
            'sample_count': len(valid),
            'horizontal_coverage': round(horizontal, 6),
            'vertical_coverage': round(vertical, 6),
            'ready': len(valid) >= 6,
            'coverage_good': horizontal >= 0.35 and vertical >= 0.20,
            'warnings': warnings,
            'source_counts': {
                'manual': sum(s.get('source') == 'manual' for s in valid),
                'auto': sum(s.get('source') == 'auto' for s in valid),
            },
        }

    def fit(self, role=None):
        """Robustly fit one camera's yaw/elevation correction without applying it."""
        role = str(role or self.selected_role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        quality = self.fit_quality(role)
        if quality['sample_count'] < 6:
            raise ValueError('；'.join(quality['warnings']))
        with self.lock:
            samples = list(self.samples[role])
            spec = self.roles[role]
            current = dict(self.corrections.get(role, {}))
        intrinsics = dict(spec.get('intrinsics', {}))
        manual = dict(self.manual_corrections.get(role, {}))
        base_azimuth = (float(spec.get('azimuth_deg', 0.0)) + self.device_heading_deg
                        + float(manual.get('azimuth_deg', 0.0)))
        base_elevation = (float(spec.get('elevation_deg', 0.0))
                          + float(manual.get('elevation_deg', 0.0)))
        roll = float(spec.get('roll_deg', spec.get('roll', 0.0)))
        valid = [sample for sample in samples
                 if all(key in sample for key in ('x', 'y', 'theoretical_azimuth',
                                                   'theoretical_elevation'))]
        true_rays = [angle_to_ray(sample['theoretical_azimuth'],
                                  sample['theoretical_elevation']) for sample in valid]

        def predicted_ray(sample, values):
            return pixel_to_world_ray(
                sample['x'], sample['y'], intrinsics,
                base_azimuth + float(values[0]),
                base_elevation + float(values[1]), roll)

        def residual(values):
            output = []
            for sample, true_ray in zip(valid, true_rays):
                predicted = predicted_ray(sample, values)
                output.extend(predicted[index] - true_ray[index] for index in range(3))
            return np.asarray(output, dtype=float)

        initial = np.asarray([
            max(-179.999, min(179.999, float(current.get('azimuth_deg', 0.0)))),
            max(-89.0, min(89.0, float(current.get('elevation_deg', 0.0)))),
        ], dtype=float)
        before_errors = [angular_error_deg(predicted_ray(sample, initial), true_ray)
                         for sample, true_ray in zip(valid, true_rays)]
        result = robust_least_squares(
            residual, initial,
            np.asarray([-180.0, -89.0]), np.asarray([180.0, 89.0]),
            max_iterations=300, f_scale=0.01)
        correction = {
            'azimuth_deg': round(angle_delta(float(result['x'][0]), 0.0), 6),
            'elevation_deg': round(float(result['x'][1]), 6),
            'samples': len(valid),
        }
        fitted_values = (correction['azimuth_deg'], correction['elevation_deg'])
        after_errors = [angular_error_deg(predicted_ray(sample, fitted_values), true_ray)
                        for sample, true_ray in zip(valid, true_rays)]
        fit_result = {
            'success': bool(result['success']),
            'message': str(result['message']),
            'function_evaluations': int(result['nfev']),
            'updated_at': time.time(),
            'sample_count': len(valid),
            'correction': correction,
            'mean_error_before_deg': round(float(np.mean(before_errors)), 6),
            'mean_error_deg': round(float(np.mean(after_errors)), 6),
            'median_error_deg': round(float(np.median(after_errors)), 6),
            'max_error_deg': round(float(np.max(after_errors)), 6),
            'horizontal_coverage': quality['horizontal_coverage'],
            'vertical_coverage': quality['vertical_coverage'],
            'coverage_good': quality['coverage_good'],
            'warnings': quality['warnings'],
        }
        with self.lock:
            self.fit_results[role] = fit_result
            self.active = False
        self.save()
        return fit_result

    def apply_fit(self, role=None):
        """Apply the most recently calculated yaw/elevation fit for one camera."""
        role = str(role or self.selected_role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        with self.lock:
            fit_result = self.fit_results.get(role)
            if not isinstance(fit_result, dict) or not isinstance(
                    fit_result.get('correction'), dict):
                raise ValueError(f'{role} 还没有可应用的拟合结果')
            correction = fit_result['correction']
            self.corrections[role] = {
                'azimuth_deg': float(correction['azimuth_deg']),
                'elevation_deg': float(correction['elevation_deg']),
                'samples': int(correction.get('samples', 0)),
            }
            fit_result['applied_at'] = time.time()
            applied = dict(self.corrections[role])
        self.save()
        return applied

    def clear_samples(self, role=None):
        """Clear one camera's samples and pending fit, retaining applied correction."""
        role = str(role or self.selected_role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        with self.lock:
            removed = len(self.samples.get(role, []))
            self.samples[role] = []
            self.fit_results[role] = None
            self.last_auto_sample.pop(role, None)
            if self.selected_role == role:
                self.active = False
        self.save()
        return removed

    def export_samples(self, role=None):
        """Create a reproducible export of samples and angle-only fit results."""
        role = str(role or self.selected_role)
        if role not in self.roles:
            raise ValueError(f'未知的标定相机：{role}')
        with self.lock:
            spec = self.roles[role]
            return {
                'exported_at': time.time(),
                'camera_role': role,
                'theoretical_origin': list(self.device_observer),
                'camera_center_origin': list(self.observers.get(role, ())),
                'device_heading_deg': self.device_heading_deg,
                'base_orientation': {
                    'azimuth_deg': float(spec.get('azimuth_deg', 0.0)),
                    'elevation_deg': float(spec.get('elevation_deg', 0.0)),
                },
                'fit_scope': 'azimuth_and_elevation_only',
                'fixed_intrinsics_unchanged': json.loads(json.dumps(
                    spec.get('intrinsics', {}))),
                'applied_correction': dict(self.corrections.get(role, {})),
                'manual_correction': dict(self.manual_corrections.get(role, {})),
                'manual_correction_history': json.loads(json.dumps(
                    self.manual_correction_history.get(role, []))),
                'center_calibration': json.loads(json.dumps(
                    self.center_calibrations.get(role))),
                'fit_result': json.loads(json.dumps(self.fit_results.get(role))),
                'sample_count': len(self.samples.get(role, [])),
                'samples': json.loads(json.dumps(self.samples.get(role, []))),
            }

    def correction(self, role):
        with self.lock:
            return dict(self.corrections.get(role, {}))

    def camera_orientation(self, role):
        role = str(role)
        with self.lock:
            spec = self.roles.get(role, {})
            fitted = self.corrections.get(role, {})
            manual = self.manual_corrections.get(role, {})
            return {
                'azimuth_deg': (
                    float(spec.get('azimuth_deg', 0.0)) + self.device_heading_deg
                    + float(fitted.get('azimuth_deg', 0.0))
                    + float(manual.get('azimuth_deg', 0.0))) % 360.0,
                'elevation_deg': (
                    float(spec.get('elevation_deg', 0.0))
                    + float(fitted.get('elevation_deg', 0.0))
                    + float(manual.get('elevation_deg', 0.0))),
                'roll_deg': float(spec.get('roll_deg', spec.get('roll', 0.0))),
            }

    def status(self):
        with self.lock:
            role = self.selected_role
            fit_results = json.loads(json.dumps(self.fit_results))
        quality_by_role = {key: self.fit_quality(key) for key in self.roles}
        with self.lock:
            orientation_by_role = {}
            for key, spec in self.roles.items():
                correction = dict(self.corrections.get(key, {}))
                manual = dict(self.manual_corrections.get(key, {}))
                base_azimuth = float(spec.get('azimuth_deg', 0.0))
                base_elevation = float(spec.get('elevation_deg', 0.0))
                fit_result = fit_results.get(key)
                sample_count = int(quality_by_role.get(key, {}).get('sample_count', 0))
                if self.active and self.selected_role == key:
                    state = 'sampling_auto' if self.mode == 'auto' else 'sampling_manual'
                elif isinstance(fit_result, dict) and not fit_result.get('applied_at'):
                    state = 'pending_apply'
                elif int(correction.get('samples', 0)) > 0:
                    state = 'applied'
                elif int(manual.get('adjustments', 0)) > 0:
                    state = 'manual_corrected'
                elif isinstance(self.center_calibrations.get(key), dict):
                    state = 'center_calibrated'
                elif sample_count >= 6:
                    state = 'ready_to_fit'
                elif sample_count > 0:
                    state = 'collecting'
                else:
                    state = 'not_calibrated'
                orientation_by_role[key] = {
                    'camera_name': str(spec.get('name', key)),
                    'base_azimuth_deg': base_azimuth,
                    'base_elevation_deg': base_elevation,
                    'device_heading_deg': self.device_heading_deg,
                    'correction_azimuth_deg': float(correction.get('azimuth_deg', 0.0)),
                    'correction_elevation_deg': float(correction.get('elevation_deg', 0.0)),
                    'manual_azimuth_deg': float(manual.get('azimuth_deg', 0.0)),
                    'manual_elevation_deg': float(manual.get('elevation_deg', 0.0)),
                    'manual_adjustments': int(manual.get('adjustments', 0)),
                    'final_azimuth_deg': (
                        base_azimuth + self.device_heading_deg
                        + float(correction.get('azimuth_deg', 0.0))
                        + float(manual.get('azimuth_deg', 0.0))) % 360.0,
                    'final_elevation_deg': (
                        base_elevation + float(correction.get('elevation_deg', 0.0))
                        + float(manual.get('elevation_deg', 0.0))),
                    'collected_samples': sample_count,
                    'applied_samples': int(correction.get('samples', 0)),
                    'state': state,
                    'applied_at': fit_result.get('applied_at') if isinstance(fit_result, dict) else None,
                }
            return {'active': self.active, 'mode': self.mode,
                    'selected_role': role,
                    'max_rtk_age_s': self.max_rtk_age_s,
                    'device_observer': list(self.device_observer),
                    'device_heading_deg': self.device_heading_deg,
                    'observers': json.loads(json.dumps(self.observers)),
                    'latest_rtk': self.latest_rtk_by_role.get(role),
                    'latest_rtk_by_role': json.loads(json.dumps(self.latest_rtk_by_role)),
                    'latest_camera_rtk_by_role': json.loads(json.dumps(
                        self.latest_camera_rtk_by_role)),
                    'rtk_history': json.loads(json.dumps(self.rtk_history.get(role, [])[-60:])),
                    'measurement_history': json.loads(json.dumps(self.samples.get(role, [])[-60:])),
                    'rtk_history_by_role': json.loads(json.dumps(
                        {key: values[-60:] for key, values in self.rtk_history.items()})),
                    'camera_rtk_history_by_role': json.loads(json.dumps(
                        {key: values[-60:] for key, values in self.camera_rtk_history.items()})),
                    'measurement_history_by_role': json.loads(json.dumps(
                        {key: values[-60:] for key, values in self.samples.items()})),
                    'error_history_by_role': json.loads(json.dumps(
                        {key: values[-100:] for key, values in self.error_history.items()})),
                    'corrections': json.loads(json.dumps(self.corrections)),
                    'manual_corrections': json.loads(json.dumps(self.manual_corrections)),
                    'manual_correction_history': json.loads(json.dumps(
                        self.manual_correction_history)),
                    'center_calibrations': json.loads(json.dumps(
                        self.center_calibrations)),
                    'orientation_by_role': orientation_by_role,
                    'fit_quality': quality_by_role.get(role, {}),
                    'fit_quality_by_role': quality_by_role,
                    'fit_result': fit_results.get(role),
                    'fit_results': fit_results,
                    'latest_visual': json.loads(json.dumps(
                        self.latest_visual_by_role.get(role))),
                    'latest_visual_by_role': json.loads(json.dumps(
                        self.latest_visual_by_role)),
                    'latest_visual_by_source': json.loads(json.dumps(
                        self.latest_visual_by_source)),
                    'error_log': self.error_log_status()}
