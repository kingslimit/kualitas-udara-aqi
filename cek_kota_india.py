"""
cek_kota_india.py
Mencari kota di India dengan stasiun paling lengkap (OpenAQ API v3).

Stasiun "lengkap" = stasiun tetap (bukan mobile) yang punya keenam polutan
(pm25, pm10, o3, no2, co, so2) dan rentang data mencakup --start sampai --end.

Cara pakai (PowerShell):
    $env:OPENAQ_API_KEY="key_kamu"
    python cek_kota_india.py                    # cek metadata (cepat, ~beberapa request)
    python cek_kota_india.py --verify           # cek ulang tanggal per-sensor (lebih akurat)
    python cek_kota_india.py --provider CPCB    # hanya provider yang namanya memuat CPCB
    python cek_kota_india.py --top 15

Output (folder data_in):
    india_stasiun_semua.csv    semua lokasi India + flag lengkap/tidak
    india_stasiun_lengkap.csv  hanya stasiun lengkap + kota
    india_kota_ranking.csv     kota diurutkan dari stasiun lengkap terbanyak
    india_location_ids.txt     daftar location_id lengkap (untuk skrip pengumpul)
"""
import argparse
import csv
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date, timedelta

import requests

BASE = "https://api.openaq.org/v3"
# ENAM parameter wajib (versi 6 parameter). Untuk kembali ke 5 parameter, hapus "pm10".
REQUIRED = {"pm25", "pm10", "o3", "no2", "co", "so2"}

# Penyeragaman nama kota yang umum berbeda penulisan
ALIAS = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "thiruvananthapuram": "Thiruvananthapuram",
    "trivandrum": "Thiruvananthapuram",
    "vizag": "Visakhapatnam",
}


class Client:
    def __init__(self, key):
        self.s = requests.Session()
        self.s.headers.update({"X-API-Key": key, "Accept": "application/json"})

    def get(self, path, params=None, retries=6):
        url = f"{BASE}{path}"
        last = "tidak ada respons"
        for attempt in range(retries):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                last = f"koneksi gagal: {e}"
                print(f"\n  ! {last}, coba lagi...", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429:
                try:
                    wait = int(float(r.headers.get("x-ratelimit-reset", "60"))) + 1
                except ValueError:
                    wait = 61
                wait = max(5, min(wait, 120))
                last = f"HTTP 429 (kena batas), tunggu {wait} detik"
                print(f"\n  ... {last}", file=sys.stderr)
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}: {r.text[:150]}"
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 401:
                sys.exit("API key ditolak (401). Cek OPENAQ_API_KEY.")
            r.raise_for_status()
            # jaga-jaga supaya tidak menembus 60 request/menit
            if r.headers.get("x-ratelimit-remaining") == "0":
                time.sleep(int(r.headers.get("x-ratelimit-reset", "5")) + 1)
            return r.json()
        raise RuntimeError(f"Gagal setelah {retries} percobaan: {path} -> {last}")


def fetch_locations(c, iso, limit_rows=None):
    out, page = [], 1
    while True:
        data = c.get("/locations", {"iso": iso, "limit": 1000, "page": page})
        res = data.get("results", [])
        out.extend(res)
        print(f"  halaman {page}: +{len(res)} (total {len(out)})")
        if len(res) < 1000 or (limit_rows and len(out) >= limit_rows):
            break
        page += 1
    return out[:limit_rows] if limit_rows else out


def utc_date(d):
    """Ambil 'YYYY-MM-DD' dari objek {'utc': '...', 'local': '...'} atau None."""
    if not d:
        return None
    v = d.get("utc") if isinstance(d, dict) else d
    return v[:10] if v else None


def norm_city(raw):
    raw = re.sub(r"\s+", " ", (raw or "").strip())
    if not raw:
        return ""
    key = raw.lower()
    return ALIAS.get(key, raw.title() if raw.islower() else raw)


def city_from_name(name):
    """Nama stasiun CPCB biasanya: 'Anand Vihar, Delhi - DPCC'."""
    if not name or "," not in name:
        return ""
    last = name.split(",")[-1]
    last = re.split(r"\s+-\s+", last)[0]
    return norm_city(last)


def get_city(loc):
    c = norm_city(loc.get("locality"))
    if c:
        return c, "locality"
    c = city_from_name(loc.get("name"))
    if c:
        return c, "nama"
    return "Tidak diketahui", "kosong"


def params_of(loc):
    return {
        (s.get("parameter") or {}).get("name") for s in (loc.get("sensors") or [])
    }


def verify_sensor_dates(c, loc_id, start, end):
    """Cek tanggal pertama/terakhir tiap sensor lima polutan untuk satu lokasi."""
    data = c.get(f"/locations/{loc_id}/sensors")
    found = {}
    for s in data.get("results", []):
        name = (s.get("parameter") or {}).get("name")
        if name in REQUIRED:
            found[name] = (utc_date(s.get("datetimeFirst")),
                           utc_date(s.get("datetimeLast")))
    reasons = []
    for p in sorted(REQUIRED):
        if p not in found:
            reasons.append(f"{p}: sensor tidak ada")
            continue
        f, l = found[p]
        if not f or not l:
            reasons.append(f"{p}: tanggal kosong")
        elif f > start:
            reasons.append(f"{p}: baru mulai {f}")
        elif l < end:
            reasons.append(f"{p}: berhenti {l}")
    return (not reasons), "; ".join(reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", default="IN")
    ap.add_argument("--start", default="2021-01-01", help="data pertama harus <= ini")
    ap.add_argument("--end", default="2025-01-01", help="data terakhir harus >= ini")
    ap.add_argument("--lima-tahun", action="store_true",
                    help="pakai 5 tahun terakhir dari hari ini (menimpa --start/--end)")
    ap.add_argument("--provider", default="", help="filter nama provider, mis. CPCB")
    ap.add_argument("--verify", action="store_true",
                    help="cek tanggal per-sensor (1 request per kandidat)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="batasi jumlah lokasi (uji)")
    ap.add_argument("--out", default="data_in")
    a = ap.parse_args()
    if a.lima_tahun:
        today = date.today()
        a.start = (today - timedelta(days=1826)).isoformat()
        a.end = (today - timedelta(days=30)).isoformat()
        print(f"Mode 5 tahun terakhir: start <= {a.start}, end >= {a.end}")

    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        sys.exit('Set dulu: $env:OPENAQ_API_KEY="key_kamu"')
    os.makedirs(a.out, exist_ok=True)
    c = Client(key)

    print(f"Mengambil lokasi negara {a.iso} ...")
    locs = fetch_locations(c, a.iso, a.limit)
    print(f"Total lokasi: {len(locs)}")

    rows = []
    for loc in locs:
        provider = (loc.get("provider") or {}).get("name", "")
        if a.provider and a.provider.lower() not in provider.lower():
            continue
        city, city_src = get_city(loc)
        coords = loc.get("coordinates") or {}
        lic = loc.get("licenses") or []
        lic_txt = "; ".join(
            (l.get("name") or "") for l in lic if isinstance(l, dict)
        )
        first = utc_date(loc.get("datetimeFirst"))
        last = utc_date(loc.get("datetimeLast"))
        has_all = REQUIRED <= params_of(loc)
        in_range = bool(first and last and first <= a.start and last >= a.end)
        rows.append({
            "location_id": loc.get("id"),
            "name": loc.get("name"),
            "city": city,
            "city_source": city_src,
            "provider": provider,
            "is_mobile": loc.get("isMobile"),
            "lat": coords.get("latitude"),
            "lon": coords.get("longitude"),
            "datetime_first": first,
            "datetime_last": last,
            "parameters": ",".join(sorted(p for p in params_of(loc) if p)),
            "has_all_params": has_all,
            "in_date_range": in_range,
            "licenses": lic_txt,
            "lengkap": has_all and in_range and not loc.get("isMobile"),
            "alasan_gugur": "",
        })

    if a.verify:
        cand = [r for r in rows if r["lengkap"]]
        print(f"Verifikasi per-sensor untuk {len(cand)} kandidat ...")
        total = len(cand)
        ok_count = 0
        errors = []
        shown = 0
        why = Counter()

        def check(r):
            ok, reason = verify_sensor_dates(c, r["location_id"], a.start, a.end)
            r["lengkap"] = ok
            r["alasan_gugur"] = reason
            return ok, reason

        for i, r in enumerate(cand, 1):
            try:
                ok, reason = check(r)
            except (RuntimeError, requests.RequestException) as e:
                r["lengkap"] = False
                r["alasan_gugur"] = "error"
                errors.append((r, str(e)))
                continue
            finally:
                time.sleep(1.1)  # jaga di bawah 60 request/menit
            ok_count += ok
            for part in reason.split("; "):
                if part:
                    why[part.split(":")[1].strip().split(" ")[0]
                        if ":" in part else part] += 1
            if not ok and shown < 5:
                shown += 1
                print(f"\n  [gugur] {r['location_id']} {r['name']}: {reason}")
            print(f"\r  {i}/{total} ({i / total * 100:5.1f}%)  lolos: {ok_count}   ",
                  end="", flush=True)
        print()
        if why:
            print("Alasan sensor gugur (jumlah sensor, bukan stasiun):")
            for k, v in why.most_common():
                print(f"  {k:<10} {v}")

        if errors:
            print(f"{len(errors)} stasiun error, coba ulang setelah jeda 30 detik ...")
            time.sleep(30)
            still = 0
            for r, _ in errors:
                try:
                    ok_count += check(r)[0]
                except (RuntimeError, requests.RequestException) as e:
                    still += 1
                    print(f"  tetap gagal: {r['location_id']} -> {e}")
                time.sleep(1.1)
            print(f"Setelah ulang: {still} stasiun masih error "
                  f"(ditandai alasan_gugur=error).")

    lengkap = [r for r in rows if r["lengkap"]]

    # ranking kota
    by_city = defaultdict(list)
    for r in lengkap:
        by_city[r["city"]].append(r)
    ranking = []
    for city, rs in by_city.items():
        ranking.append({
            "city": city,
            "stasiun_lengkap": len(rs),
            "provider": ",".join(sorted({r["provider"] for r in rs})),
            "data_pertama_paling_awal": min(r["datetime_first"] for r in rs),
            "data_terakhir_paling_baru": max(r["datetime_last"] for r in rs),
        })
    ranking.sort(key=lambda x: (-x["stasiun_lengkap"], x["city"]))

    def write_csv(path, data):
        if not data:
            open(path, "w").close()
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_csv(os.path.join(a.out, "india_stasiun_semua.csv"), rows)
    write_csv(os.path.join(a.out, "india_stasiun_lengkap.csv"), lengkap)
    write_csv(os.path.join(a.out, "india_kota_ranking.csv"), ranking)
    with open(os.path.join(a.out, "india_location_ids.txt"), "w") as f:
        f.write("\n".join(str(r["location_id"]) for r in lengkap))

    # ringkasan
    unk = sum(1 for r in lengkap if r["city"] == "Tidak diketahui")
    print("\n=== RINGKASAN ===")
    print(f"Lokasi dicek            : {len(rows)}")
    print(f"Punya 5 polutan         : {sum(r['has_all_params'] for r in rows)}")
    print(f"Lengkap (+rentang tgl)  : {len(lengkap)}"
          f"{' (terverifikasi per-sensor)' if a.verify else ' (dari metadata)'}")
    print(f"Jumlah kota             : {len(ranking)}")
    print(f"Kota tidak diketahui    : {unk} stasiun")
    print(f"\nTop {a.top} kota:")
    print(f"{'No':>3}  {'Kota':<28}{'Stasiun':>8}  Provider")
    for i, r in enumerate(ranking[:a.top], 1):
        print(f"{i:>3}  {r['city']:<28}{r['stasiun_lengkap']:>8}  {r['provider']}")
    print(f"\nFile disimpan di folder: {a.out}")


if __name__ == "__main__":
    main()