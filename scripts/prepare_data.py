"""Extract the two study sites from the Building Data Genome Project 2 raw files.
Input : BDG2 electricity.csv, metadata.csv, weather.csv  (https://github.com/buds-lab/building-data-genome-project-2)
Output: data/<site>.csv  (hourly kWh per building + air temperature, 2016-2017) and data/buildings.csv
Usage : python scripts/prepare_data.py path/to/bdg2_folder
"""
import sys, pandas as pd
SRC = sys.argv[1] if len(sys.argv) > 1 else "bdg2"
SITES = {
    "Fox": ["Fox_education_Long", "Fox_education_Delma", "Fox_education_Tonya", "Fox_education_Rosie",
            "Fox_education_Andre", "Fox_office_Thelma", "Fox_lodging_Wallace"],
    "Wolf": ["Wolf_education_Tori", "Wolf_education_Dorris", "Wolf_education_Loren", "Wolf_education_Laurinda",
             "Wolf_education_Joaquin", "Wolf_public_Norma", "Wolf_office_Cary"],
}
meta = pd.read_csv(f"{SRC}/metadata.csv")
cols = ["timestamp"] + [b for bs in SITES.values() for b in bs]
el = pd.read_csv(f"{SRC}/electricity.csv", usecols=cols, parse_dates=["timestamp"]).set_index("timestamp")
we = pd.read_csv(f"{SRC}/weather.csv", parse_dates=["timestamp"])
rows = []
for site, bs in SITES.items():
    t = we[we.site_id == site].set_index("timestamp")["airTemperature"]
    df = el[bs].copy()
    df.columns = [b.split("_")[-1] for b in bs]
    df["temp_c"] = t.reindex(df.index)
    df.to_csv(f"data/{site.lower()}.csv", float_format="%.4f")
    for b in bs:
        r = meta[meta.building_id == b].iloc[0]
        rows.append(dict(site=site, building=b.split("_")[-1], bdg2_id=b, use=r.sub_primaryspaceusage,
                         sqm=r.sqm, timezone=r.timezone))
pd.DataFrame(rows).to_csv("data/buildings.csv", index=False)
print("done")
