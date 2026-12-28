"""Hermetic Jetson sysfs telemetry and NVML selection tests; no board required."""
import errno
from unittest import mock

import pytest
from serve import telemetry as t


def put(root, path, value):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(value), encoding='utf-8')
    return p


@pytest.fixture
def tree(tmp_path):
    put(tmp_path, 'devices/platform/17000000.gpu/load', 375)
    put(tmp_path, 'class/thermal/thermal_zone1/type', 'gpu-thermal')
    put(tmp_path, 'class/thermal/thermal_zone1/temp', 51000)
    put(tmp_path, 'class/hwmon/hwmon0/name', 'ina3221')
    put(tmp_path, 'class/hwmon/hwmon0/in1_label', 'VDD_GPU_SOC')
    put(tmp_path, 'class/hwmon/hwmon0/power1_input', 4200000)
    return tmp_path


def reader(root, nv=None):
    return t._Jetson(sysfs=str(root), nv=nv)


def test_conversion_and_clamping(tree):
    r = reader(tree)
    assert r.ok()
    assert r.read() == {'unified': True, 'util': 37.5, 'temp': 51.0, 'power': 4.2}
    put(tree, 'devices/platform/17000000.gpu/load', 1500)
    assert r.read()['util'] == 100
    put(tree, 'devices/platform/17000000.gpu/load', -10)
    assert r.read()['util'] == 0
    put(tree, 'devices/platform/17000000.gpu/load', 'invalid')
    assert r.read().get('util') is None


def test_thermal_and_rail_fallbacks_on_bad_readings(tree, monkeypatch):
    put(tree, 'class/thermal/thermal_zone2/type', 'gpu2-thermal')
    put(tree, 'class/thermal/thermal_zone2/temp', 62000)
    put(tree, 'class/hwmon/hwmon0/in2_label', 'VDD_CPU_GPU_CV')
    put(tree, 'class/hwmon/hwmon0/power2_input', 7000000)
    put(tree, 'class/hwmon/hwmon0/in3_label', 'VDD_GPU')
    put(tree, 'class/hwmon/hwmon0/power3_input', 3000000)
    real = t._Amd._int
    def enodata(path):
        if str(path).endswith(('thermal_zone1/temp', 'power1_input')):
            # _int handles kernel read errors, including ENODATA.
            return None
        return real(path)
    monkeypatch.setattr(t._Amd, '_int', enodata)
    assert reader(tree).read()['temp'] == 62
    assert reader(tree).read()['power'] == 7
    (tree / 'class/hwmon/hwmon0/power2_input').unlink()
    assert reader(tree).read()['power'] == 3
    put(tree, 'class/thermal/thermal_zone2/temp', 0)
    assert reader(tree).read().get('temp') is None


def test_enodata_is_handled(tree, monkeypatch):
    real_open = open
    def failing(path, *args, **kwargs):
        if str(path).endswith('power1_input'):
            raise OSError(errno.ENODATA, 'no data')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr('builtins.open', failing)
    assert reader(tree).read().get('power') is None


def test_ina3221_voltage_current_and_rail_priority(tree, monkeypatch):
    # The first device cannot read this rail; the second has the same rail.
    (tree / 'class/hwmon/hwmon0/power1_input').unlink()
    put(tree, 'class/hwmon/hwmon0/in1_input', 20112)
    put(tree, 'class/hwmon/hwmon0/curr1_input', 160)
    put(tree, 'class/hwmon/hwmon1/name', 'ina3221')
    put(tree, 'class/hwmon/hwmon1/in1_label', 'VDD_GPU_SOC')
    put(tree, 'class/hwmon/hwmon1/in1_input', 20112)
    put(tree, 'class/hwmon/hwmon1/curr1_input', 160)
    put(tree, 'class/hwmon/hwmon0/in2_label', 'VDD_CPU_GPU_CV')
    put(tree, 'class/hwmon/hwmon0/in2_input', 10000)
    put(tree, 'class/hwmon/hwmon0/curr2_input', 100)
    real_open = open
    unavailable = {'hwmon0/curr1_input'}
    def failing(path, *args, **kwargs):
        if any(str(path).endswith(suffix) for suffix in unavailable):
            raise OSError(errno.ENODATA, 'rail is off')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr('builtins.open', failing)
    assert reader(tree).read()['power'] == pytest.approx(3.21792)
    unavailable.add('hwmon1/curr1_input')
    assert reader(tree).read()['power'] == 1.0
    unavailable.remove('hwmon1/curr1_input')
    # A readable direct power value takes precedence over voltage * current.
    put(tree, 'class/hwmon/hwmon1/power1_input', 4200000)
    assert reader(tree).read()['power'] == 4.2
    (tree / 'class/hwmon/hwmon1/power1_input').unlink()
    put(tree, 'class/hwmon/hwmon1/curr1_input', -1)
    assert reader(tree).read()['power'] == 1.0
    put(tree, 'class/hwmon/hwmon1/curr1_input', 0)
    assert reader(tree).read()['power'] == 0.0


def test_idle_junction_fallback_and_gpu_priority(tree, monkeypatch):
    put(tree, 'class/thermal/thermal_zone0/type', 'cpu-thermal')
    put(tree, 'class/thermal/thermal_zone0/temp', 75000)
    put(tree, 'class/thermal/thermal_zone2/type', 'gpu-other')
    put(tree, 'class/thermal/thermal_zone2/temp', 62000)
    put(tree, 'class/thermal/thermal_zone3/type', 'tj-thermal')
    put(tree, 'class/thermal/thermal_zone3/temp', 57000)
    put(tree, 'class/thermal/thermal_zone4/type', 'board-thermal')
    put(tree, 'class/thermal/thermal_zone4/temp', 43000)
    assert reader(tree).read()['temp'] == 51
    real_open = open
    def failing(path, *args, **kwargs):
        if str(path).endswith('thermal_zone1/temp'):
            raise OSError(errno.ENODATA, 'GPU power-gated')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr('builtins.open', failing)
    assert reader(tree).read()['temp'] == 62
    (tree / 'class/thermal/thermal_zone2/temp').unlink()
    assert reader(tree).read()['temp'] == 57
    (tree / 'class/thermal/thermal_zone3/temp').unlink()
    assert reader(tree).read().get('temp') is None


@pytest.mark.parametrize('path', ['devices/platform/gpu.0/load', 'devices/gpu.0/load'])
def test_legacy_load_paths(tmp_path, path):
    put(tmp_path, path, 125)
    r = reader(tmp_path)
    assert r.ok() and r.read()['util'] == 12.5
    assert len(r.loads) == len(set(r.loads)) == 1


def test_nvml_merge_and_reader_selection(tree, monkeypatch):
    nv = mock.Mock()
    nv.ok.return_value = True
    nv.name.return_value = 'NVIDIA Orin'
    nv.read.return_value = {'util': 0, 'temp': None, 'power': None, 'mem_used': 123, 'mem_total': 456}
    monkeypatch.setattr(t, '_Nvml', lambda index: nv)
    r = t.gpu_reader(sysfs=str(tree))
    assert isinstance(r, t._Jetson) and r.name() == 'NVIDIA Orin'
    assert r.read() == {'util': 0, 'temp': 51, 'power': 4.2, 'mem_used': 123, 'mem_total': 456, 'unified': True}
    nv.read.return_value = {'util': 10, 'temp': 40, 'power': 2}
    assert (r.read()['util'], r.read()['temp'], r.read()['power']) == (10, 40, 2)
    nv.ok.return_value = False
    assert isinstance(t.gpu_reader(sysfs=str(tree)), t._Jetson)
    assert t.gpu_reader(index=1, sysfs=str(tree)) is not r


def test_discrete_never_probes_jetson(tree, monkeypatch):
    nv = mock.Mock()
    nv.ok.return_value = True
    nv.name.return_value = 'NVIDIA GeForce RTX 4090'
    monkeypatch.setattr(t, '_Nvml', lambda index: nv)
    with mock.patch.object(t, '_Jetson', side_effect=AssertionError('sysfs accessed')):
        assert t.gpu_reader(sysfs=str(tree)) is nv


def test_no_load_no_jetson_and_wrong_platform(tree, monkeypatch):
    assert not t._Jetson(index=1, sysfs=str(tree)).ok()
    monkeypatch.setattr(t.sys, 'platform', 'win32')
    assert not reader(tree).ok()
