"""
ambil_data_india.py
Mengunduh data HARIAN (pm25, pm10, o3, no2, co, so2) dari OpenAQ v3 untuk semua stasiun
di data_in/india_location_ids.txt (hasil cek_kota_india.py).

Bisa dilanjutkan kalau terputus: sensor yang sudah selesai dicatat di
data_in/.done_sensors.txt dan dilewati saat dijalankan ulang.

Butuh cek_kota_india.py di folder yang sama.

Pakai (PowerShell):
    $env:OPENAQ_API_KEY="key_kamu"
    python ambil_data_india.py --limit 3        # uji kecil (3 stasiun)
    python ambil_data_india.py                  # penuh
    python ambil_data_india.py --from 2021-01-01 --to 2025-12-31

Output (folder data_in):
    openaq_locations.csv      metadata stasiun (kota, provider, lisensi, id sensor)
    openaq_measurements.csv   data harian format long
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import date, timedelta

import requests

from cek_kota_india import REQUIRED, Client, get_city

PARAMS = sorted(REQUIRED)
MEAS_FIELDS = ["location_id", "sensor_id", "parameter", "units", "date_local",
               "datetime_utc", "datetime_local", "value", "percent_coverage",
               "observed_count", "expected_count"]
LOC_FIELDS = ["location_id", "name", "city", "city_source", "locality", "provider",
              "owner", "timezone", "lat", "lon", "licenses",
              "datetime_first", "datetime_last"] + [f"sensor_{p}" for p in PARAMS]
PAUSE = 1.05  # detik antar request, supaya di bawah 60 request/menit


def read_ids(path, limit):
    if not os.path.exists(path):
        sys.exit(f"File {path} tidak ada. Jalankan cek_kota_india.py dulu.")
    with open(path) as f:
        ids = [int(x) for x in f.read().split() if x.strip().isdigit()]
    ids = list(dict.fromkeys(ids))  # buang duplikat, urutan tetap
    return ids[:limit] if limit else ids


def fetch_location(c, loc_id):
    data = c.get(f"/locations/{loc_id}")
    res = data.get("results") or []
    if not res:
        return None
    loc = res[0]
    city, city_src = get_city(loc)
    coords = loc.get("coordinates") or {}
    lic = "; ".join((l.get("name") or "") for l in (loc.get("licenses") or [])
                    if isinstance(l, dict))
    sensors, dup = {}, 0
    for s in loc.get("sensors") or []:
        p = s.get("parameter") or {}
        name = p.get("name")
        if name in REQUIRED:
            if name in sensors:
                dup += 1
            sensors.setdefault(name, []).append(
                {"sensor_id": s.get("id"), "units": p.get("units")})
    d = lambda k: ((loc.get(k) or {}).get("utc") or "")[:10]
    row = {
        "location_id": loc_id, "name": loc.get("name"), "city": city,
        "city_source": city_src, "locality": loc.get("locality") or "",
        "provider": (loc.get("provider") or {}).get("name", ""),
        "owner": (loc.get("owner") or {}).get("name", ""),
        "timezone": loc.get("timezone") or "",
        "lat": coords.get("latitude"), "lon": coords.get("longitude"),
        "licenses": lic, "datetime_first": d("datetimeFirst"),
        "datetime_last": d("datetimeLast"),
    }
    for p in PARAMS:
        row[f"sensor_{p}"] = ";".join(str(x["sensor_id"]) for x in sensors.get(p, []))
    return {"row": row, "sensors": sensors, "dup": dup}


def fetch_days(c, sensor_id, dfrom, dto):
    """Ambil semua halaman data harian satu sensor.
    Rentang request dilebarkan 1 hari di kedua sisi karena hari lokal India (UTC+5:30)
    dimulai pukul 18:30 UTC hari sebelumnya; penyaringan tepat dilakukan di parse_rows."""
    start = (date.fromisoformat(dfrom) - timedelta(days=1)).isoformat()
    end = (date.fromisoformat(dto) + timedelta(days=1)).isoformat()
    out, page = [], 1
    while True:
        data = c.get(f"/sensors/{sensor_id}/days", {
            "datetime_from": f"{start}T00:00:00Z",
            "datetime_to": f"{end}T23:59:59Z",
            "limit": 1000, "page": page})
        res = data.get("results", [])
        out.extend(res)
        time.sleep(PAUSE)
        if len(res) < 1000:
            break
        page += 1
    return out


def parse_rows(results, loc_id, sensor_id, param, fallback_units, dfrom, dto):
    rows = []
    for r in results:
        if r.get("value") is None:
            continue
        df = (r.get("period") or {}).get("datetimeFrom") or {}
        local, utc = df.get("local") or "", df.get("utc") or ""
        day = local[:10]
        if not day or not (dfrom <= day <= dto):
            continue
        cov = r.get("coverage") or {}
        units = (r.get("parameter") or {}).get("units") or fallback_units
        rows.append({
            "location_id": loc_id, "sensor_id": sensor_id, "parameter": param,
            "units": units, "date_local": day, "datetime_utc": utc,
            "datetime_local": local, "value": r.get("value"),
            "percent_coverage": cov.get("percentCoverage"),
            "observed_count": cov.get("observedCount"),
            "expected_count": cov.get("expectedCount"),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=os.path.join("data_in", "india_location_ids.txt"))
    ap.add_argument("--from", dest="dfrom", default="2019-01-01")
    ap.add_argument("--to", dest="dto", default="2025-12-31")
    ap.add_argument("--limit", type=int, default=None, help="batasi jumlah stasiun (uji)")
    ap.add_argument("--out", default="data_in")
    a = ap.parse_args()

    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        sys.exit('Set dulu: $env:OPENAQ_API_KEY="key_kamu"')
    os.makedirs(a.out, exist_ok=True)
    c = Client(key)

    ids = read_ids(a.ids, a.limit)
    print(f"Stasiun dari {a.ids}: {len(ids)}")
    print(f"Rentang data: {a.dfrom} s/d {a.dto}")

    # --- 1. metadata stasiun (cache supaya tidak diulang) ---
    loc_cache_path = os.path.join(a.out, ".locations_cache_v2.json")
    locs = {}
    if os.path.exists(loc_cache_path):
        with open(loc_cache_path, encoding="utf-8") as f:
            locs = json.load(f)
    todo = [i for i in ids if str(i) not in locs]
    for n, loc_id in enumerate(todo, 1):
        try:
            info = fetch_location(c, loc_id)
        except (RuntimeError, requests.RequestException) as e:
            print(f"\n  lokasi {loc_id} gagal: {e}")
            continue
        time.sleep(PAUSE)
        if info is None:
            print(f"\n  lokasi {loc_id}: tidak ditemukan")
            continue
        if info["dup"]:
            print(f"\n  lokasi {loc_id}: {info['dup']} sensor ganda, semuanya diambil")
        locs[str(loc_id)] = info
        print(f"\r  metadata {n}/{len(todo)} ({n / len(todo) * 100:5.1f}%)",
              end="", flush=True)
    if todo:
        print()
        with open(loc_cache_path, "w", encoding="utf-8") as f:
            json.dump(locs, f)

    with open(os.path.join(a.out, "openaq_locations.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOC_FIELDS, extrasaction="ignore")
        w.writeheader()
        for i in ids:
            if str(i) in locs:
                w.writerow(locs[str(i)]["row"])

    # --- 2. daftar sensor yang harus diambil ---
    tasks = []
    for i in ids:
        info = locs.get(str(i))
        if not info:
            continue
        for p in PARAMS:
            found = [s for s in info["sensors"].get(p, []) if s.get("sensor_id")]
            for s in found:
                tasks.append((i, p, s["sensor_id"], s.get("units")))
            if not found:
                print(f"  peringatan: lokasi {i} tidak punya sensor {p}")

    done_path = os.path.join(a.out, ".done_sensors.txt")
    done = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            done = {x.strip() for x in f if x.strip()}
    pending = [t for t in tasks if str(t[2]) not in done]
    print(f"Sensor total: {len(tasks)}, sudah selesai: {len(tasks) - len(pending)}, "
          f"akan diambil: {len(pending)}")
    if pending:
        est = len(pending) * 3 * PAUSE / 60
        print(f"Perkiraan waktu: sampai {est:.0f} menit")

    # --- 3. unduh data harian ---
    meas_path = os.path.join(a.out, "openaq_measurements.csv")
    new_file = not os.path.exists(meas_path) or os.path.getsize(meas_path) == 0
    fout = open(meas_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fout, fieldnames=MEAS_FIELDS)
    if new_file:
        w.writeheader()

    total_rows, failed = 0, []

    def run(task):
        loc_id, p, sid, units = task
        res = fetch_days(c, sid, a.dfrom, a.dto)
        rows = parse_rows(res, loc_id, sid, p, units, a.dfrom, a.dto)
        w.writerows(rows)
        fout.flush()
        with open(done_path, "a") as f:
            f.write(f"{sid}\n")
        return len(rows)

    for n, t in enumerate(pending, 1):
        try:
            total_rows += run(t)
        except (RuntimeError, requests.RequestException) as e:
            failed.append(t)
            print(f"\n  gagal: lokasi {t[0]} {t[1]} (sensor {t[2]}): {e}")
        print(f"\r  stasiun {ids.index(t[0]) + 1}/{len(ids)} | "
              f"sensor {n}/{len(pending)} ({n / len(pending) * 100:5.1f}%)  "
              f"baris: {total_rows:,}   ", end="", flush=True)
    print()

    if failed:
        print(f"{len(failed)} sensor gagal, ulang setelah jeda 30 detik ...")
        time.sleep(30)
        still = []
        for t in failed:
            try:
                total_rows += run(t)
            except (RuntimeError, requests.RequestException) as e:
                still.append(t)
                print(f"  tetap gagal: lokasi {t[0]} {t[1]} -> {e}")
        failed = still
    fout.close()

    with open(os.path.join(a.out, ".failed_sensors.txt"), "w") as f:
        for t in failed:
            f.write(f"{t[0]},{t[1]},{t[2]}\n")

    print("\n=== SELESAI ===")
    print(f"Baris baru di run ini : {total_rows:,}")
    print(f"Sensor masih gagal    : {len(failed)} "
          f"(jalankan ulang perintah yang sama untuk mencoba lagi)")
    print(f"File data             : {meas_path}")
    print(f"File stasiun          : {os.path.join(a.out, 'openaq_locations.csv')}")


if __name__ == "__main__":
    main()