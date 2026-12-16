#!/usr/bin/env python3
"""
fix_netcdf.py - generalized NetCDF time-coordinate compatibility repair (command-line utility).

What it does
------------
Scans a folder of NetCDF files (.nc, .nc4, .cdf), identifies the CF time coordinate from
metadata, diagnoses recognized time-encoding problems, and - only when a rule can be applied
safely - writes a repaired COPY as <stem>_fixed<ext>. Originals are never modified.

Recognized rules (everything else is diagnosed and SKIPPED, never guessed):
  * integer "months since <month-start reference>" in standard/gregorian/proleptic_gregorian,
    noleap/365_day, all_leap/366_day, 360_day or julian calendars
        -> "days since <reference>" with exact calendar month starts (day 1 convention).
        preserve mode: calendar and reference stay as they are (360_day: offset*30).
        visualization mode   : non-Gregorian calendar labels (year/month/1) are mapped to
                       proleptic_gregorian dates and the calendar attribute is updated.
  * day/hour/minute/second encodings: left unchanged, except in visualization mode where a supported
    non-Gregorian calendar is converted by label (y/m/d/h/m/s) to proleptic_gregorian, and only
    when every label is a valid Gregorian date and order/uniqueness are preserved.
  * "years since": ambiguous, always skipped (unless it is a confirmed static singleton layer).
  * singleton time dimension: NEVER assumed static. Needs --static-mode drop-time|placeholder
    AND explicit --confirm-static PATTERN for the file.


Exit status: 0 = every file REPAIRED / NO_CHANGE / DRY_RUN; 1 = at least one FAILED or
SKIPPED_UNSUPPORTED file; 2 = command-line or environment error.

Time bounds, climatology, packed time (scale_factor/add_offset), validity attributes and
ancillary references to the time variable are not transformed: a file that needs repair AND has
any of them is skipped with an explanation (never silently discarded).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import itertools
import logging
import os
import re
import shutil
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

EXIT_OK, EXIT_PROBLEMS, EXIT_ENV = 0, 1, 2

try:
    import cftime
    import h5netcdf  # noqa: F401  (engine used for validation of HDF5-backed files)
    import h5py
    import netCDF4
    import pandas as pd  # noqa: F401  (required by xarray; labels are compared without it)
    import xarray as xr
except ImportError as exc:  # pragma: no cover - environment problem
    sys.stderr.write(
        "Missing dependency: %s\nInstall with:\n"
        "  python -m pip install numpy pandas xarray netCDF4 h5netcdf h5py cftime\n" % exc)
    raise SystemExit(EXIT_ENV)

LOG = logging.getLogger("fix_netcdf")

EXTS = {".nc", ".nc4", ".cdf"}
GREG_FAMILY = {"standard", "gregorian", "proleptic_gregorian"}
SUPPORTED_CALS = GREG_FAMILY | {"noleap", "365_day", "all_leap", "366_day", "360_day", "julian"}
CAL_CANON = {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}
UNIT_FAMILIES = {
    "day": "day", "days": "day", "d": "day",
    "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour", "h": "hour",
    "minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute",
    "second": "second", "seconds": "second", "sec": "second", "secs": "second", "s": "second",
}
UNITS_RE = re.compile(r"^\s*([A-Za-z_]+)\s+since\s+(.+?)\s*$", re.I)
REF_RE = re.compile(
    r"^(\d{1,4})-(\d{1,2})-(\d{1,2})"
    r"(?:[T ](\d{1,2})(?::(\d{1,2})(?::(\d{1,2})(\.\d*)?)?)?)?"
    r"\s*(Z|UTC|[+-]\d{1,2}(?::?\d{2})?)?$", re.I)
UNSUPPORTED_TIME_ATTRS = ("scale_factor", "add_offset", "bounds", "climatology",
                          "missing_value", "valid_min", "valid_max", "valid_range")
NOLEAP_CUM = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
LEAP_CUM = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]

COMPATIBILITY_NOTE = ("Visualization software compatibility is not verified by this tool; only standard xarray/netCDF4 "
              "decoding was checked.")


class Unsupported(Exception):
    """Recognized as outside the safe scope; file is skipped with this explanation."""


class RepairError(Exception):
    """A check failed; the file must not be published."""

    def __init__(self, stage: str, message: str):
        super().__init__("[%s] %s" % (stage, message))
        self.stage, self.message = stage, message


@dataclass
class Plan:
    action: str                       # NO_CHANGE | EDIT_TIME | STATIC_DROP | STATIC_PLACEHOLDER
    classification: str
    reason: str = ""
    valid_encoding: bool = False
    time_var: str = ""
    new_values: Optional[np.ndarray] = None
    new_units: str = ""
    new_calendar: Optional[str] = None      # None = calendar attribute untouched
    extra_attrs: Dict[str, str] = field(default_factory=dict)
    expected_labels: List[tuple] = field(default_factory=list)


@dataclass
class Report:
    path: str
    rel: str
    status: str = "PENDING"
    reason: str = ""
    stage: str = ""
    fmt: str = ""
    time_var: str = ""
    units: str = ""
    calendar: str = ""
    classification: str = ""
    xr_default: str = ""
    h5_default: str = ""
    decode_errors: str = ""
    action: str = ""
    new_units: str = ""
    new_calendar: str = ""
    output: str = ""
    sha_before: str = ""
    sha_after: str = ""
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append((name, bool(ok), detail))
        LOG.info("    [%s] %s%s", "PASS" if ok else "FAIL", name, (" - " + detail) if detail else "")
        if not ok:
            raise RepairError(self.stage or "check", "%s failed. %s" % (name, detail))


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------

def as_str(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def canon(cal: str) -> str:
    return CAL_CANON.get(cal, cal)


def sha256_of(path: Path, block: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(block), b""):
            h.update(buf)
    return h.hexdigest()


def values_equal(a, b) -> bool:
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
        return as_str(a) == as_str(b)
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    return bool(np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))


def attrs_of(v) -> Dict[str, object]:
    return {k: v.getncattr(k) for k in v.ncattrs()}


def attrs_equal(a: Dict[str, object], b: Dict[str, object]) -> bool:
    return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)


def parse_ref(s: str) -> Optional[dict]:
    m = REF_RE.match(s.strip())
    if not m:
        return None
    g = m.groups()
    return dict(y=int(g[0]), m=int(g[1]), d=int(g[2]), hh=int(g[3] or 0), mi=int(g[4] or 0),
                ss=int(g[5] or 0), frac=bool(g[6] and g[6].strip(".").strip("0")), tz=g[7] is not None)


def fmt_ref(y, m, d, hh=0, mi=0, ss=0) -> str:
    base = "%04d-%02d-%02d" % (y, m, d)
    return base if hh == mi == ss == 0 else base + " %02d:%02d:%02d" % (hh, mi, ss)


def label(o) -> tuple:
    return (o.year, o.month, o.day, o.hour, o.minute, o.second, o.microsecond)


def decode_labels(vals: np.ndarray, units: str, cal: str) -> List[tuple]:
    try:
        objs = cftime.num2date(np.asarray(vals, dtype=np.float64), units, calendar=canon(cal),
                               only_use_cftime_datetimes=True)
    except Exception as exc:
        raise Unsupported("cftime cannot decode %r in calendar %r: %s" % (units, cal, exc))
    return [label(o) for o in np.atleast_1d(objs)]


def labels_from_values(vals) -> List[Optional[tuple]]:
    out: List[Optional[tuple]] = []
    for v in np.asarray(vals).reshape(-1):
        if isinstance(v, np.datetime64):
            if np.isnat(v):
                out.append(None)
                continue
            d = v.astype("datetime64[us]").astype(dt.datetime)
            out.append((d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond))
        elif hasattr(v, "year") and hasattr(v, "microsecond"):
            out.append(label(v))
        else:
            out.append(None)
    return out


def strictly_increasing(seq: Sequence) -> bool:
    return all(a < b for a, b in zip(seq, seq[1:]))


def cast_values(vals: np.ndarray, dtype: np.dtype) -> np.ndarray:
    vals = np.asarray(vals, dtype=np.float64)
    if dtype.kind == "f":
        out = vals.astype(dtype)
        if not np.array_equal(out.astype(np.float64), vals):
            raise Unsupported("new time offsets are not exactly representable in %s" % dtype)
        return out
    if dtype.kind in "iu":
        if not np.array_equal(vals, np.round(vals)):
            raise Unsupported("new time offsets are fractional but time dtype is %s" % dtype)
        info = np.iinfo(dtype)
        if vals.min() < info.min or vals.max() > info.max:
            raise Unsupported("new time offsets overflow %s" % dtype)
        return vals.astype(dtype)
    raise Unsupported("unsupported time dtype %s" % dtype)


def read_raw(t) -> np.ndarray:
    t.set_auto_maskandscale(False)
    raw = np.asarray(t[:])
    if raw.ndim != 1:
        raise Unsupported("time variable is not 1-D")
    if not np.all(np.isfinite(raw)):
        raise Unsupported("time values contain NaN/Inf")
    return raw


def month_start_days(cal: str, y: int, m: int) -> Optional[int]:
    """Independent day counter used to cross-check cftime. None where no simple formula exists."""
    if cal in ("standard", "proleptic_gregorian") and 1 <= y <= 9999:
        return dt.date(y, m, 1).toordinal()
    if cal == "noleap":
        return 365 * y + NOLEAP_CUM[m - 1]
    if cal == "all_leap":
        return 366 * y + LEAP_CUM[m - 1]
    if cal == "360_day":
        return 360 * y + 30 * (m - 1)
    return None


# --------------------------------------------------------------------------------------
# block iteration (bounded memory, also when one leading slice exceeds the budget)
# --------------------------------------------------------------------------------------

def block_shape(shape: Sequence[int], itemsize: int, max_bytes: int) -> List[int]:
    budget = max(1, max_bytes // max(1, itemsize))
    blk, acc = [1] * len(shape), 1
    for ax in range(len(shape) - 1, -1, -1):
        take = max(1, min(shape[ax], budget // acc))
        blk[ax] = take
        acc *= take
        if take < shape[ax]:
            break
    return blk


def iter_blocks(shape: Sequence[int], itemsize: int, max_bytes: int) -> Iterator[Tuple[slice, ...]]:
    if any(s == 0 for s in shape):
        return
    blk = block_shape(shape, itemsize, max_bytes)
    for starts in itertools.product(*[range(0, s, b) for s, b in zip(shape, blk)]):
        yield tuple(slice(st, min(st + b, s)) for st, b, s in zip(starts, blk, shape))


def get_block(v, idx: tuple) -> np.ndarray:
    return np.asarray(v[idx] if idx else v[...])


def compare_data(a, b, max_bytes: int, src_time_axis: Optional[int] = None) -> Tuple[bool, str]:
    """Raw (unmasked/unscaled) comparison in bounded blocks. b's shape drives the blocking;
    a is indexed at 0 along src_time_axis when that axis was dropped in b."""
    if a.dtype != b.dtype:
        return False, "dtype differs (%s vs %s)" % (a.dtype, b.dtype)
    shape = tuple(b.shape)
    n = 0
    for bs in iter_blocks(shape, b.dtype.itemsize, max_bytes):
        sidx = list(bs)
        if src_time_axis is not None:
            sidx.insert(src_time_axis, 0)
        x, y = get_block(a, tuple(sidx)), get_block(b, bs)
        same = (np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
        if not same:
            return False, "mismatch in block starting at %s" % [s.start for s in bs]
        n += 1
    if not shape:
        x, y = get_block(a, (0,) if src_time_axis is not None else ()), get_block(b, ())
        same = (np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
        return bool(same), "scalar"
    return True, "%d element(s) compared in %d bounded block(s)" % (int(np.prod(shape, dtype=np.int64)), n)


# --------------------------------------------------------------------------------------
# detection and planning
# --------------------------------------------------------------------------------------

def detect_format(path: Path) -> Tuple[str, str]:
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head[:3] == b"CDF" and head[3:4] in (b"\x01", b"\x02", b"\x05"):
        return "classic", {b"\x01": "classic NetCDF (CDF-1)", b"\x02": "classic NetCDF (CDF-2, 64-bit offset)",
                           b"\x05": "classic NetCDF (CDF-5, 64-bit data)"}[head[3:4]]
    if h5py.is_hdf5(str(path)):
        return "hdf5", "HDF5-backed NetCDF-4"
    raise Unsupported("unrecognized file signature (not classic NetCDF or HDF5)")


def try_open(path: Path, engine: Optional[str]) -> Tuple[str, str]:
    try:
        with xr.open_dataset(path, engine=engine) if engine else xr.open_dataset(path):
            pass
        return "OK", ""
    except Exception as exc:  # the actual exception is the diagnosis
        return "FAILED(%s)" % type(exc).__name__, ("%s: %s" % (type(exc).__name__, exc))[:600]


def find_time_coords(nc) -> List[str]:
    cands = []
    for name, v in nc.variables.items():
        at = attrs_of(v)
        std = as_str(at.get("standard_name", "")).strip().lower()
        axis = as_str(at.get("axis", "")).strip().upper()
        units = as_str(at.get("units", "")).strip()
        if (std == "time" or axis == "T" or (units and UNITS_RE.match(units))
                or (name.lower() == "time" and v.dimensions == (name,))):
            cands.append(name)
    referenced = set()
    for name in cands:
        for a in ("bounds", "climatology"):
            if a in nc.variables[name].ncattrs():
                referenced.add(as_str(nc.variables[name].getncattr(a)).strip())
    cands = [c for c in cands if c not in referenced]
    if len(cands) > 1:
        raise Unsupported("multiple/ambiguous time axes: %s" % cands)
    return cands


def blockers(nc, tname: str, attrs: dict) -> None:
    bad = [a for a in UNSUPPORTED_TIME_ATTRS if a in attrs]
    if bad:
        raise Unsupported("time variable has attributes this tool cannot transform consistently: %s" % bad)
    for name, v in nc.variables.items():
        if name == tname:
            continue
        for a in ("bounds", "climatology", "ancillary_variables"):
            if a in v.ncattrs() and tname in as_str(v.getncattr(a)).split():
                raise Unsupported("variable %r references the time variable through %r" % (name, a))


def plan_day_like(nc, t, tname, attrs, units, uname_raw, ref, cal, opts) -> Plan:
    if opts.calendar_mode != "visualization" or cal in GREG_FAMILY:
        return Plan("NO_CHANGE", "valid %s-based encoding" % UNIT_FAMILIES[uname_raw.lower()],
                    "valid encoding left unchanged", valid_encoding=True, time_var=tname)
    if cal not in SUPPORTED_CALS:
        raise Unsupported("visualization conversion: calendar %r not supported" % cal)
    blockers(nc, tname, attrs)
    if ref is None or ref["tz"] or ref["frac"]:
        raise Unsupported("visualization conversion: reference date %r not parseable without time zone/fraction" % units)
    raw = read_raw(t)
    src = decode_labels(raw, units, cal)
    if not strictly_increasing(src):
        raise Unsupported("time labels are duplicated or not strictly increasing")
    new_units = "%s since %s" % (uname_raw, fmt_ref(ref["y"], ref["m"], ref["d"], ref["hh"], ref["mi"], ref["ss"]))
    try:
        cftime.datetime(ref["y"], ref["m"], ref["d"], ref["hh"], ref["mi"], ref["ss"], calendar="proleptic_gregorian")
        objs = [cftime.datetime(*lab, calendar="proleptic_gregorian") for lab in src]
    except ValueError as exc:
        raise Unsupported("label has no proleptic Gregorian equivalent: %s" % exc)
    vals = np.asarray(cftime.date2num(objs, new_units, calendar="proleptic_gregorian"), dtype=np.float64)
    cast = cast_values(vals, t.dtype)
    if decode_labels(cast, new_units, "proleptic_gregorian") != src:
        raise Unsupported("round-trip of converted labels does not reproduce the source labels")
    return Plan("EDIT_TIME", "%s-based %s labels -> proleptic_gregorian (visualization)" % (uname_raw, cal),
                "calendar-label conversion (visualization mode; elapsed-time semantics change)", time_var=tname,
                new_values=cast, new_units=new_units, new_calendar="proleptic_gregorian",
                expected_labels=src)


def plan_months(nc, t, tname, attrs, units, ref_s, ref, cal, opts) -> Plan:
    if ref is None or ref["tz"] or ref["frac"]:
        raise Unsupported("'months since' reference is not an unambiguous date")
    if ref["d"] != 1 or ref["hh"] or ref["mi"] or ref["ss"]:
        raise Unsupported("'months since' reference %r is not an unambiguous month start" % ref_s)
    if cal not in SUPPORTED_CALS:
        raise Unsupported("calendar %r not supported for 'months since'" % cal)
    blockers(nc, tname, attrs)
    raw = read_raw(t)
    if not np.array_equal(raw, np.round(raw)):
        raise Unsupported("'months since' offsets are fractional")
    off = np.round(raw).astype(np.int64)
    if not strictly_increasing(off.tolist()):
        raise Unsupported("month offsets are duplicated or not strictly increasing")
    ry, rm = ref["y"], ref["m"]
    total = ry * 12 + (rm - 1) + off
    yy, mm = total // 12, total % 12 + 1
    if ry < 1 or yy.min() < 1 or yy.max() > 9999:
        raise Unsupported("resulting years outside 1..9999")
    if cal in ("standard", "gregorian") and min((ry, rm), (int(yy.min()), int(mm[np.argmin(yy * 12 + mm)]))) < (1582, 11):
        raise Unsupported("standard calendar before the 1582 Gregorian reform is ambiguous")
    labels = [(int(y), int(m), 1, 0, 0, 0, 0) for y, m in zip(yy, mm)]
    convert = opts.calendar_mode == "visualization" and cal not in GREG_FAMILY
    out_cal = "proleptic_gregorian" if convert else cal
    new_units = ("days since " + fmt_ref(ry, rm, 1)) if convert else ("days since " + ref_s.strip())
    try:
        objs = [cftime.datetime(y, m, 1, calendar=canon(out_cal)) for (y, m, *_r) in labels]
    except ValueError as exc:
        raise Unsupported("invalid month-start date: %s" % exc)
    days = np.asarray(cftime.date2num(objs, new_units, calendar=canon(out_cal)), dtype=np.float64)
    base = month_start_days(canon(out_cal), ry, rm)
    if base is not None:
        expect = np.array([month_start_days(canon(out_cal), y, m) - base for (y, m, *_r) in labels], dtype=np.float64)
        if not np.array_equal(expect, days):
            raise Unsupported("independent day arithmetic disagrees with cftime")
        if canon(out_cal) == "360_day" and not np.array_equal(days, off * 30.0):
            raise Unsupported("360_day offsets are not offset*30")
    cast = cast_values(days, t.dtype)
    if decode_labels(cast, new_units, out_cal) != labels:
        raise Unsupported("decode round-trip of the repaired axis does not reproduce month starts")
    cls = "'months since' (%s) -> days since, month-start convention%s" % (
        cal, "; calendar mapped to proleptic_gregorian (visualization)" if convert else "")
    return Plan("EDIT_TIME", cls, "month starts (day 1) written as days since reference", time_var=tname,
                new_values=cast, new_units=new_units, new_calendar="proleptic_gregorian" if convert else None,
                expected_labels=labels)


def classify_time(nc, t, tname, attrs, opts) -> Plan:
    units = as_str(attrs.get("units", "")).strip()
    cal = as_str(attrs["calendar"]).strip().lower() if "calendar" in attrs else "standard"
    if not units:
        raise Unsupported("time coordinate has no units")
    m = UNITS_RE.match(units)
    if not m:
        raise Unsupported("time units %r are not CF 'unit since reference'" % units)
    uname, ref_s = m.group(1), m.group(2)
    ref = parse_ref(ref_s)
    low = uname.lower()
    if low in UNIT_FAMILIES:
        return plan_day_like(nc, t, tname, attrs, units, uname, ref, cal, opts)
    if low in ("month", "months"):
        return plan_months(nc, t, tname, attrs, units, ref_s, ref, cal, opts)
    if low in ("year", "years"):
        raise Unsupported("'years since' is ambiguous (not blindly scaled to days)")
    raise Unsupported("time unit %r is not supported" % uname)


def check_streamable(nc, tname: str) -> None:
    if nc.data_model.startswith("NETCDF4") and (nc.cmptypes or nc.vltypes or nc.enumtypes):
        raise Unsupported("user-defined types (compound/vlen/enum) cannot be rewritten safely")
    for name, v in nc.variables.items():
        if name == tname:
            continue
        if not isinstance(v.datatype, np.dtype) or v.dtype.kind not in "iufS":
            raise Unsupported("variable %r has an unsupported datatype for streaming rewrite" % name)
        if nc.data_model.startswith("NETCDF4"):
            f = v.filters()
            if any(f.get(k) for k in ("szip", "zstd", "bzip2", "blosc")):
                raise Unsupported("variable %r uses a compression filter this tool cannot re-create" % name)


def confirmed_static(rel: str, patterns: Sequence[str]) -> bool:
    low, name = rel.lower(), rel.lower().rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(low, p.lower()) or fnmatch.fnmatch(name, p.lower()) for p in patterns)


def static_plan(nc, t, tname, attrs, opts, rep: Report, why: str) -> Plan:
    if opts.static_mode == "skip":
        raise Unsupported("singleton time dimension with unsupported encoding (%s); static status is not "
                          "established by metadata. If this is a confirmed static layer, re-run with "
                          "--static-mode drop-time|placeholder and --confirm-static for this file" % why)
    if not confirmed_static(rep.rel, opts.confirm_static):
        raise Unsupported("static mode requested but this file is not confirmed static (--confirm-static)")
    blockers(nc, tname, attrs)
    if opts.static_mode == "drop-time":
        check_streamable(nc, tname)
        return Plan("STATIC_DROP", "confirmed static layer: singleton time dimension dropped",
                    "time dimension removed after user confirmation", time_var=tname)
    d = dt.date.fromisoformat(opts.static_date)
    new_units = "days since %s" % d.isoformat()
    extra = {"time_is_synthetic_placeholder": "true: non-observational timestamp assigned by fix_netcdf.py",
             "original_time_units": as_str(attrs.get("units", "")),
             "original_time_value": "%s" % np.asarray(t[:]).reshape(-1)[0]}
    return Plan("STATIC_PLACEHOLDER", "confirmed static layer: synthetic placeholder timestamp",
                "placeholder timestamp %s (non-observational)" % d, time_var=tname,
                new_values=cast_values(np.zeros(1), t.dtype), new_units=new_units,
                new_calendar="proleptic_gregorian", extra_attrs=extra,
                expected_labels=[(d.year, d.month, d.day, 0, 0, 0, 0)])


def make_plan(nc, rep: Report, opts) -> Plan:
    cands = find_time_coords(nc)
    if not cands:
        if any(d.lower() == "time" for d in nc.dimensions):
            raise Unsupported("a 'time' dimension exists but no time coordinate variable was identified")
        return Plan("NO_CHANGE", "no time coordinate", "no time dimension/coordinate: no repair needed")
    tname = cands[0]
    t = nc.variables[tname]
    rep.time_var = tname
    attrs = attrs_of(t)
    rep.units = as_str(attrs.get("units", ""))
    rep.calendar = as_str(attrs["calendar"]) if "calendar" in attrs else "(absent: CF default standard)"
    if t.dimensions != (tname,):
        raise Unsupported("time variable %r is not a 1-D coordinate variable" % tname)
    if not isinstance(t.datatype, np.dtype) or t.dtype.kind not in "iuf":
        raise Unsupported("time variable has non-numeric dtype")
    try:
        plan = classify_time(nc, t, tname, attrs, opts)
    except Unsupported as exc:
        if len(nc.dimensions[tname]) == 1:
            plan = static_plan(nc, t, tname, attrs, opts, rep, str(exc))
        else:
            raise
    if plan.new_values is not None and "_FillValue" in attrs:
        fv = np.asarray(attrs["_FillValue"], dtype=np.float64)
        if np.any(np.asarray(plan.new_values, dtype=np.float64) == fv) or np.any(read_raw(t) == fv):
            raise Unsupported("time _FillValue collides with time values")
    plan.time_var = tname
    return plan


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------

def edit_copy(src: Path, tmp: Path, plan: Plan) -> None:
    shutil.copyfile(src, tmp)  # byte-for-byte copy, then edit time only
    with netCDF4.Dataset(tmp, "r+") as nc:
        t = nc.variables[plan.time_var]
        t.set_auto_maskandscale(False)
        t[:] = plan.new_values
        t.setncattr("units", plan.new_units)
        if plan.new_calendar:
            t.setncattr("calendar", plan.new_calendar)
        for k, v in plan.extra_attrs.items():
            t.setncattr(k, v)


def fix_coordinates(value, tname: str) -> Optional[str]:
    toks = [x for x in as_str(value).split() if x != tname]
    return " ".join(toks) if toks else None


def build_static_drop(src: Path, tmp: Path, tname: str, max_bytes: int) -> None:
    with netCDF4.Dataset(src, "r") as a:
        a.set_auto_maskandscale(False)
        fmt = a.data_model
        is4 = fmt.startswith("NETCDF4")
        with netCDF4.Dataset(tmp, "w", format=fmt) as b:
            b.set_auto_maskandscale(False)
            for k in a.ncattrs():
                b.setncattr(k, a.getncattr(k))
            for name, d in a.dimensions.items():
                if name != tname:
                    b.createDimension(name, None if d.isunlimited() else len(d))
            for name, v in a.variables.items():
                if name == tname:
                    continue
                dims = tuple(x for x in v.dimensions if x != tname)
                fv = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
                kw: dict = {}
                if is4:
                    f = v.filters()
                    kw.update(zlib=bool(f["zlib"]), shuffle=bool(f["shuffle"]), fletcher32=bool(f["fletcher32"]),
                              endian=v.endian())
                    if f["zlib"]:
                        kw["complevel"] = f["complevel"]
                    ch = v.chunking()
                    if ch != "contiguous":
                        cs = [c for c, dn in zip(ch, v.dimensions) if dn != tname]
                        if cs:
                            kw["chunksizes"] = cs
                    elif dims:
                        kw["contiguous"] = True
                nv = b.createVariable(name, v.dtype, dims, fill_value=fv, **kw)
                nv.set_auto_maskandscale(False)
                for k in v.ncattrs():
                    if k == "_FillValue":
                        continue
                    val = v.getncattr(k)
                    if k == "coordinates":
                        val = fix_coordinates(val, tname)
                        if val is None:
                            continue
                    nv.setncattr(k, val)
                tax = v.dimensions.index(tname) if tname in v.dimensions else None
                out_shape = tuple(s for s, dn in zip(v.shape, v.dimensions) if dn != tname)
                if not out_shape:
                    data = get_block(v, (0,) if tax is not None else ())
                    nv.assignValue(data)
                    continue
                for bs in iter_blocks(out_shape, v.dtype.itemsize, max_bytes):
                    sidx = list(bs)
                    if tax is not None:
                        sidx.insert(tax, 0)
                    nv[bs] = get_block(v, tuple(sidx))


# --------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------

def h5_signature(path: Path) -> Dict[str, dict]:
    sig: Dict[str, dict] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            sig[name] = dict(dtype=str(obj.dtype), shape=obj.shape, chunks=obj.chunks,
                             compression=obj.compression, compression_opts=obj.compression_opts,
                             shuffle=obj.shuffle, fletcher32=obj.fletcher32, scaleoffset=obj.scaleoffset,
                             fillvalue=repr(obj.fillvalue))
        else:
            sig[name] = dict(group=True)

    with h5py.File(path, "r") as h5:
        h5.visititems(visit)
    return sig


def check_decode(out: Path, tname: str, expected: List[tuple], engine: str, rep: Report) -> None:
    try:
        with xr.open_dataset(out, engine=engine) as ds:
            got = labels_from_values(ds[tname].values)
    except Exception as exc:
        rep.check("[%s] default decoding opens output" % engine, False, "%s: %s" % (type(exc).__name__, exc))
        return
    rep.check("[%s] default decoding yields expected time labels" % engine, got == expected,
              "%d labels, first=%s last=%s" % (len(got), got[:1], got[-1:]))


def validate_edit(src: Path, out: Path, plan: Plan, kind: str, rep: Report, max_bytes: int) -> None:
    rep.stage = "validate"
    tname = plan.time_var
    for eng in ["netcdf4"] + (["h5netcdf"] if kind == "hdf5" else []):
        check_decode(out, tname, plan.expected_labels, eng, rep)
    if kind == "classic":
        LOG.info("    h5netcdf validation not applicable to classic NetCDF")
    with netCDF4.Dataset(src, "r") as a, netCDF4.Dataset(out, "r") as b:
        a.set_auto_maskandscale(False)
        b.set_auto_maskandscale(False)
        rep.check("data model identical", a.data_model == b.data_model, a.data_model)
        rep.check("dimensions identical",
                  {k: (len(d), d.isunlimited()) for k, d in a.dimensions.items()}
                  == {k: (len(d), d.isunlimited()) for k, d in b.dimensions.items()})
        rep.check("variable names identical", list(a.variables) == list(b.variables))
        rep.check("global attributes identical", attrs_equal(attrs_of(a), attrs_of(b)))
        for name, va in a.variables.items():
            vb = b.variables[name]
            exp = attrs_of(va)
            if name == tname:
                exp["units"] = plan.new_units
                if plan.new_calendar:
                    exp["calendar"] = plan.new_calendar
                exp.update(plan.extra_attrs)
            rep.check("'%s' attributes as documented" % name, attrs_equal(exp, attrs_of(vb)))
            rep.check("'%s' dtype/dimensions/filters/chunking identical" % name,
                      va.dtype == vb.dtype and va.dimensions == vb.dimensions and va.shape == vb.shape
                      and va.filters() == vb.filters() and va.chunking() == vb.chunking())
            if name != tname:
                ok, detail = compare_data(va, vb, max_bytes)
                rep.check("raw data identical: %s" % name, ok, detail)
        tnew = np.asarray(b.variables[tname][:])
        rep.check("time values equal planned values",
                  tnew.dtype == plan.new_values.dtype and np.array_equal(tnew, plan.new_values),
                  "first=%s last=%s" % (tnew[:1], tnew[-1:]))
    if kind == "hdf5":
        sa, sb = h5_signature(src), h5_signature(out)
        rep.check("HDF5 object set identical", sa.keys() == sb.keys())
        diffs = [k for k in sa if sa[k] != sb[k]]
        rep.check("HDF5 dtype/chunks/compression/shuffle/fillvalue identical", not diffs,
                  "differs: %s" % diffs if diffs else "all datasets match")


def validate_drop(src: Path, out: Path, tname: str, kind: str, rep: Report, max_bytes: int) -> None:
    rep.stage = "validate"
    for eng in ["netcdf4"] + (["h5netcdf"] if kind == "hdf5" else []):
        try:
            with xr.open_dataset(out, engine=eng) as ds:
                rep.check("[%s] default decoding opens output without time dimension" % eng,
                          tname not in ds.dims and tname not in ds.variables, "dims=%s" % dict(ds.sizes))
        except RepairError:
            raise
        except Exception as exc:
            rep.check("[%s] default decoding opens output" % eng, False, "%s: %s" % (type(exc).__name__, exc))
    with netCDF4.Dataset(src, "r") as a, netCDF4.Dataset(out, "r") as b:
        a.set_auto_maskandscale(False)
        b.set_auto_maskandscale(False)
        rep.check("data model identical", a.data_model == b.data_model)
        rep.check("dimensions identical except time",
                  {k: (len(d), d.isunlimited()) for k, d in a.dimensions.items() if k != tname}
                  == {k: (len(d), d.isunlimited()) for k, d in b.dimensions.items()})
        rep.check("variables identical except time", [n for n in a.variables if n != tname] == list(b.variables))
        rep.check("global attributes identical", attrs_equal(attrs_of(a), attrs_of(b)))
        for name, va in a.variables.items():
            if name == tname:
                continue
            vb = b.variables[name]
            exp = attrs_of(va)
            if "coordinates" in exp:
                new = fix_coordinates(exp["coordinates"], tname)
                exp.pop("coordinates")
                if new is not None:
                    exp["coordinates"] = new
            exp_dims = tuple(x for x in va.dimensions if x != tname)
            rep.check("'%s' attributes/dtype/dimensions/filters as expected" % name,
                      attrs_equal(exp, attrs_of(vb)) and va.dtype == vb.dtype and vb.dimensions == exp_dims
                      and va.filters() == vb.filters())
            ch = va.chunking()
            exp_ch = ch if ch == "contiguous" else [c for c, dn in zip(ch, va.dimensions) if dn != tname]
            got_ch = vb.chunking()
            rep.check("'%s' chunking preserved" % name,
                      (exp_ch == got_ch) or (exp_ch == [] and got_ch == "contiguous")
                      or (exp_ch == "contiguous" and got_ch == "contiguous") or (list(exp_ch) == list(got_ch)))
            tax = va.dimensions.index(tname) if tname in va.dimensions else None
            ok, detail = compare_data(va, vb, max_bytes, src_time_axis=tax)
            rep.check("raw data identical to original singleton slice: %s" % name, ok, detail)


# --------------------------------------------------------------------------------------
# per-file driver
# --------------------------------------------------------------------------------------

def free_space_ok(target_dir: Path, size: int) -> Tuple[bool, str]:
    p = target_dir
    while not p.exists() and p != p.parent:
        p = p.parent
    free, need = shutil.disk_usage(p).free, size * 105 // 100 + 64 * 1024 * 1024
    return free >= need, "free=%.2f GB needed~%.2f GB" % (free / 1e9, need / 1e9)


def process_file(src: Path, rel: Path, final: Path, opts) -> Report:
    rep = Report(path=str(src), rel=rel.as_posix(), output=str(final))
    tmp: Optional[Path] = None
    LOG.info("=== %s", rep.rel)
    try:
        rep.stage = "detect"
        if final.resolve() == src.resolve():
            raise RepairError("setup", "output path equals source path")
        kind, rep.fmt = detect_format(src)
        LOG.info("    format: %s", rep.fmt)

        rep.stage = "diagnose"
        try:
            with netCDF4.Dataset(src, "r") as nc:
                groups = list(nc.groups)
        except Exception as exc:
            raise RepairError("diagnose", "netCDF4 cannot open file: %s: %s" % (type(exc).__name__, exc))
        if groups:
            raise Unsupported("group layouts are not supported (groups: %s)" % groups)
        try:
            with xr.open_dataset(src, decode_times=False, engine="netcdf4"):
                pass
        except Exception as exc:
            raise RepairError("diagnose", "xarray(decode_times=False) cannot open file: %s: %s"
                              % (type(exc).__name__, exc))
        rep.xr_default, err1 = try_open(src, None)
        if kind == "hdf5":
            rep.h5_default, err2 = try_open(src, "h5netcdf")
        else:
            rep.h5_default, err2 = "n/a (classic NetCDF)", ""
        rep.decode_errors = " | ".join(x for x in (err1, ("h5netcdf: " + err2) if err2 else "") if x)
        LOG.info("    xarray default decoding: %s | h5netcdf: %s", rep.xr_default, rep.h5_default)
        if rep.decode_errors:
            LOG.info("    decoding exception(s): %s", rep.decode_errors)

        with netCDF4.Dataset(src, "r") as nc:
            plan = make_plan(nc, rep, opts)
        rep.classification, rep.action = plan.classification, plan.action
        rep.new_units = plan.new_units
        rep.new_calendar = plan.new_calendar or ""
        LOG.info("    time coordinate: %s | units=%r calendar=%s", rep.time_var or "-", rep.units, rep.calendar)
        LOG.info("    classification: %s | action: %s", plan.classification, plan.action)

        if plan.action == "NO_CHANGE":
            if plan.valid_encoding and rep.xr_default != "OK":
                raise Unsupported("encoding looks valid but xarray default decoding fails and no recognized "
                                  "rule applies: %s" % rep.decode_errors)
            rep.status, rep.reason = "NO_CHANGE", plan.reason
            return rep
        if opts.dry_run:
            rep.status = "DRY_RUN"
            rep.reason = "would apply: %s -> new units %r%s" % (
                plan.reason, plan.new_units, (", calendar %r" % plan.new_calendar) if plan.new_calendar else "")
            return rep

        rep.stage = "setup"
        if final.exists() and not opts.overwrite:
            raise RepairError("setup", "output exists (use --overwrite): %s" % final)
        final.parent.mkdir(parents=True, exist_ok=True)
        ok, detail = free_space_ok(final.parent, src.stat().st_size)
        rep.check("free disk space in output directory", ok, detail)
        rep.sha_before = sha256_of(src)
        LOG.info("    source sha256 %s", rep.sha_before)
        fd, name = tempfile.mkstemp(prefix=".%s." % final.name, suffix=".tmp", dir=str(final.parent))
        os.close(fd)
        tmp = Path(name)

        rep.stage = "convert"
        if plan.action == "STATIC_DROP":
            build_static_drop(src, tmp, plan.time_var, opts.max_bytes)
            validate_drop(src, tmp, plan.time_var, kind, rep, opts.max_bytes)
        else:
            edit_copy(src, tmp, plan)
            validate_edit(src, tmp, plan, kind, rep, opts.max_bytes)

        rep.stage = "integrity"
        rep.sha_after = sha256_of(src)
        rep.check("source unchanged (sha256 before == after)", rep.sha_before == rep.sha_after)
        rep.stage = "publish"
        if final.exists() and not opts.overwrite:
            raise RepairError("publish", "output appeared during processing: %s" % final)
        os.replace(tmp, final)
        tmp = None
        rep.status, rep.reason = "REPAIRED", "all checks passed; %s" % plan.reason
        LOG.info("    REPAIRED -> %s", final)
    except Unsupported as exc:
        rep.status, rep.reason = "SKIPPED_UNSUPPORTED", str(exc)
        LOG.warning("    SKIPPED_UNSUPPORTED: %s", exc)
    except RepairError as exc:
        rep.status, rep.reason = "FAILED", exc.message
        LOG.error("    FAILED (%s): %s", exc.stage, exc.message)
    except Exception as exc:
        rep.status, rep.reason = "FAILED", "%s: %s" % (type(exc).__name__, exc)
        LOG.error("    FAILED (%s), unexpected error:\n%s", rep.stage, traceback.format_exc())
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError as exc:
                LOG.warning("    could not remove temporary file %s: %s", tmp, exc)
        if rep.sha_before and not rep.sha_after and src.is_file():
            try:
                rep.sha_after = sha256_of(src)
                if rep.sha_after != rep.sha_before:
                    rep.status, rep.reason = "FAILED", "source file changed during processing"
            except OSError:
                pass
    return rep


# --------------------------------------------------------------------------------------
# discovery, reporting, CLI
# --------------------------------------------------------------------------------------

def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def discover(input_dir: Path, out_root: Path, recursive: bool) -> List[Path]:
    found: List[Path] = []
    for root, dirs, files in os.walk(input_dir):
        rp = Path(root)
        dirs[:] = sorted(d for d in dirs if recursive and not is_inside(rp / d, out_root))
        for f in sorted(files):
            p = rp / f
            if p.suffix.lower() not in EXTS or f.startswith(".") or f.lower().endswith(".tmp") or ".tmp" in f.lower():
                continue
            if p.stem.lower().endswith("_fixed") or is_inside(p, out_root):
                continue
            found.append(p)
        if not recursive:
            break
    return found


def write_csv(path: Path, reps: List[Report]) -> None:
    cols = ["file", "status", "reason", "detected_format", "time_coordinate", "original_units",
            "original_calendar", "classification", "xarray_default_decoding", "h5netcdf_default_decoding",
            "decoding_errors", "selected_action", "new_units", "new_calendar", "output_path",
            "checks_passed", "checks_failed", "sha256_source_before", "sha256_source_after", "compatibility_note"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in reps:
            w.writerow([r.path, r.status, r.reason, r.fmt, r.time_var, r.units, r.calendar, r.classification,
                        r.xr_default, r.h5_default, r.decode_errors, r.action, r.new_units,
                        r.new_calendar or "unchanged", r.output if r.status == "REPAIRED" else "",
                        sum(1 for c in r.checks if c[1]), sum(1 for c in r.checks if not c[1]),
                        r.sha_before, r.sha_after, COMPATIBILITY_NOTE])


def setup_logging(log_path: Path) -> None:
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(sh)
    LOG.addHandler(fh)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repair recognized NetCDF time-coordinate compatibility issues on COPIES of the inputs.")
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, default=None, help="default: <input-dir>/fixed")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="replace existing *_fixed outputs")
    p.add_argument("--dry-run", action="store_true", help="diagnose and plan only; no repaired datasets")
    p.add_argument("--calendar-mode", choices=("preserve", "visualization"), default="preserve")
    p.add_argument("--static-mode", choices=("skip", "drop-time", "placeholder"), default="skip")
    p.add_argument("--static-date", default=None, help="YYYY-MM-DD synthetic timestamp (placeholder mode)")
    p.add_argument("--confirm-static", action="append", default=[], metavar="PATTERN",
                   help="file name / relative-path glob you confirm is a STATIC layer (repeatable)")
    p.add_argument("--max-chunk-mib", type=float, default=64.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)  # argparse errors exit with status 2
    if not args.input_dir.is_dir():
        sys.stderr.write("Input directory does not exist: %s\n" % args.input_dir)
        return EXIT_ENV
    if args.max_chunk_mib <= 0:
        sys.stderr.write("--max-chunk-mib must be positive\n")
        return EXIT_ENV
    if args.static_mode != "skip" and not args.confirm_static:
        sys.stderr.write("--static-mode %s requires at least one --confirm-static PATTERN\n" % args.static_mode)
        return EXIT_ENV
    if args.static_mode == "placeholder":
        try:
            dt.date.fromisoformat(args.static_date or "")
        except ValueError:
            sys.stderr.write("--static-mode placeholder requires --static-date YYYY-MM-DD\n")
            return EXIT_ENV
    elif args.static_date is not None:
        sys.stderr.write("--static-date is only used with --static-mode placeholder\n")
        return EXIT_ENV
    args.max_bytes = int(args.max_chunk_mib * 1024 * 1024)

    out_root = args.output_dir if args.output_dir else args.input_dir / "fixed"
    if out_root.exists() and not out_root.is_dir():
        sys.stderr.write("Output path is not a directory: %s\n" % out_root)
        return EXIT_ENV
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path, csv_path = out_root / ("fix_netcdf_%s.log" % stamp), out_root / ("fix_netcdf_%s.csv" % stamp)
    setup_logging(log_path)

    files = discover(args.input_dir, out_root, args.recursive)
    jobs, seen = [], {}
    for src in files:
        rel = src.relative_to(args.input_dir)
        final = out_root / rel.parent / ("%s_fixed%s" % (src.stem, src.suffix))
        key = str(final.resolve()).lower() if os.name == "nt" else str(final.resolve())
        if key in seen or any(final.resolve() == s.resolve() for s in files):
            LOG.error("Output collision for %s (also %s). Aborting.", final, seen.get(key))
            return EXIT_ENV
        seen[key] = src
        jobs.append((src, rel, final))

    LOG.info("fix_netcdf | input=%s | output=%s | files=%d | calendar-mode=%s | static-mode=%s | dry-run=%s",
             args.input_dir, out_root, len(jobs), args.calendar_mode, args.static_mode, args.dry_run)
    reports: List[Report] = []
    try:
        for src, rel, final in jobs:  # sequential on purpose (bounded memory, isolated failures)
            reports.append(process_file(src, rel, final, args))
    finally:
        write_csv(csv_path, reports)

    counts: Dict[str, int] = {}
    LOG.info("")
    LOG.info("SUMMARY")
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        LOG.info("  %-20s %s%s", r.status, r.rel, "" if r.status in ("REPAIRED", "NO_CHANGE") else "  -> " + r.reason)
    LOG.info("Totals: %s", ", ".join("%s=%d" % kv for kv in sorted(counts.items())) or "no files found")
    LOG.info("Report: %s | %s", log_path, csv_path)
    LOG.info("Originals were not modified or deleted. %s", COMPATIBILITY_NOTE)
    bad = counts.get("FAILED", 0) + counts.get("SKIPPED_UNSUPPORTED", 0)
    return EXIT_OK if bad == 0 else EXIT_PROBLEMS


if __name__ == "__main__":
    sys.exit(main())