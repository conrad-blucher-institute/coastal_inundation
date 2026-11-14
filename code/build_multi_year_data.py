"""Downloads NOAA data for more years and builds the multi-year files. Run from the repo root:

    python code/build_multi_year_data.py

Everything goes in data/derived/, which stays out of git because it can be rebuilt from this script.
- PL_<year>.csv and POC_<year>.csv: one year each, in the same format and with the same time labels as the existing files.
    Port Lavaca is in the STND datum, labeled 6 min after NOAA's time, as NOAA_PortLavaca2022_wl_u_vwind_6min.csv is.
    Port O'Connor is STND - 3.479 m, labeled at NOAA's time, as Port_O_Connor_2022.csv is.
- PL_<a>-<b>.csv and POC_<a>-<b>.csv: unbroken training ranges.
- PL_kfold_no<year>.csv and POC_kfold_no<year>.csv: all fold years with one year blanked out, kept on one unbroken time grid
    so rows near the blanked year are dropped instead of being joined across it.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / 'data' / 'derived'
CACHE = OUT / 'noaa_months'
PORT_LAVACA, PORT_OCONNOR = 8773259, 8773701
POC_OFFSET_M = 3.479
YEARS = range(2018, 2024)
RANGES = [(2021, 2022), (2020, 2022), (2018, 2022)]
FOLD_YEARS = range(2019, 2024)


def month(station, product, year, number):
    """One month from NOAA's API, saved so a rerun doesn't download it again. Months NOAA has no data for are saved empty."""
    path = CACHE / f"{station}_{product}_{year}_{number:02d}.json"
    if path.exists():
        return json.loads(path.read_text())
    begin = pd.Timestamp(year, number, 1)
    end = begin + pd.offsets.MonthEnd(0)
    datum = '&datum=STND' if product == 'water_level' else ''
    url = (f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product={product}&station={station}&begin_date={begin:%Y%m%d}"
           f"&end_date={end:%Y%m%d}{datum}&time_zone=gmt&units=metric&format=json&application=coastal_inundation")
    for attempt in range(4):
        try:
            data = json.load(urllib.request.urlopen(url, timeout=120)).get('data', [])
            path.write_text(json.dumps(data))
            return data
        except Exception as error:
            if attempt == 3:
                raise RuntimeError(f"{station} {product} {year}-{number:02d}: {error}")
            time.sleep(5 * (attempt + 1))


def series(station, product):
    jobs = [(station, product, y, m) for y in [YEARS[0] - 1] + list(YEARS) for m in range(1, 13)]
    with ThreadPoolExecutor(6) as pool:
        rows = [row for part in pool.map(lambda j: month(*j), jobs) for row in part]
    return pd.DataFrame(rows)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / '.gitignore').write_text('*\n')

    level = series(PORT_LAVACA, 'water_level')
    level = pd.Series(pd.to_numeric(level['v'], errors='coerce').values, index=pd.to_datetime(level['t'])).groupby(level=0).first()
    wind = series(PORT_LAVACA, 'wind')
    speed, direction = pd.to_numeric(wind['s'], errors='coerce').values, np.deg2rad(pd.to_numeric(wind['d'], errors='coerce').values)
    times = pd.to_datetime(wind['t'])
    uwind = pd.Series(-speed * np.sin(direction), index=times).groupby(level=0).first()
    vwind = pd.Series(-speed * np.cos(direction), index=times).groupby(level=0).first()
    other = series(PORT_OCONNOR, 'water_level')
    other = pd.Series(pd.to_numeric(other['v'], errors='coerce').values - POC_OFFSET_M, index=pd.to_datetime(other['t'])).groupby(level=0).first()

    grid = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31 23:54", freq='6min')
    earlier = grid - pd.Timedelta(minutes=6)
    station = pd.DataFrame({'wl': level.reindex(earlier).values, 'uwind': uwind.reindex(earlier).values, 'vwind': vwind.reindex(earlier).values}, index=grid).round({'wl': 3, 'uwind': 6, 'vwind': 6})
    harbor = pd.DataFrame({'water_level_m': other.reindex(grid).round(3).values}, index=grid)

    def write(frame, name, column):
        out = frame.copy()
        out.index = out.index.strftime('%Y-%m-%d %H:%M')
        out.index.name = column
        out.to_csv(OUT / name, lineterminator='\n')

    print("year | Port Lavaca wl % missing | wind % missing | POC % missing")
    for year in YEARS:
        s, h = station.loc[str(year)], harbor.loc[str(year)]
        write(s, f"PL_{year}.csv", 'DateTime')
        write(h, f"POC_{year}.csv", 'time_utc')
        print(f"{year} | {s.wl.isna().mean() * 100:.2f} | {s.uwind.isna().mean() * 100:.2f} | {h.water_level_m.isna().mean() * 100:.2f}")
    for a, b in RANGES:
        write(station.loc[str(a):str(b)], f"PL_{a}-{b}.csv", 'DateTime')
        write(harbor.loc[str(a):str(b)], f"POC_{a}-{b}.csv", 'time_utc')
    span = (str(FOLD_YEARS[0]), str(FOLD_YEARS[-1]))
    for year in FOLD_YEARS:
        s, h = station.loc[span[0]:span[1]].copy(), harbor.loc[span[0]:span[1]].copy()
        s.loc[str(year)] = np.nan
        h.loc[str(year)] = np.nan
        write(s, f"PL_kfold_no{year}.csv", 'DateTime')
        write(h, f"POC_kfold_no{year}.csv", 'time_utc')

    # The rebuilt years must match the files already in the repo
    for year, name in ((2022, 'NOAA_PortLavaca2022_wl_u_vwind_6min.csv'), (2023, 'NOAA_PortLavaca2023_wl_u_vwind_6min.csv')):
        known = pd.read_csv(REPO / 'data' / name, parse_dates=['DateTime']).set_index('DateTime')
        diff = (known - station.loc[str(year)].reindex(known.index)).abs().max()
        print(f"check Port Lavaca {year}: largest differences", diff.round(4).to_dict())
        known = pd.read_csv(REPO / 'data' / f"Port_O_Connor_{year}.csv", parse_dates=['time_utc']).set_index('time_utc')['water_level_m']
        print(f"check POC {year}: largest difference", round(float((known - harbor['water_level_m'].reindex(known.index)).abs().max()), 4))


if __name__ == '__main__':
    main()
