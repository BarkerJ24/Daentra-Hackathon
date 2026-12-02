# Respiratory Capacity Planner

A synthetic hospital operations preview for one med-surg unit per forecast. It illustrates weekly COVID-19, influenza, and RSV projections at 1, 2, and 4 weeks, projected occupancy against staffed beds, and a nested model comparison: admissions only, then wastewater, weather, and EPA AQS air-quality features.

## Run the preview

From this directory:

```bash
python -m http.server 8000
```

Open <http://localhost:8000>. There are no dependencies, credentials, or backend. Every displayed measure and search mapping is fabricated. Searching a ZIP or state changes labels only; it does not fetch public data or resolve a real monitoring area.

## Try the interactions

- Select COVID-19, influenza, or RSV and switch between rising and downward demo scenarios.
- Change the occupancy review threshold or current census/staffed-bed inputs. The preview flags high occupancy at the editable threshold and shows downward occupancy without a low-occupancy alert.
- Open **Hospital data** to download a CSV template or synthetic sample, upload a CSV for local column mapping and validation, and add a few weekly rows manually.
- Uploaded CSVs are read in the browser. This preview does not train a forecast model or send files to a server.

At least 52 weeks are recommended for seasonal context; shorter histories are accepted with a warning. Use aggregate weekly data only—no patient-level records.

See [PRD.md](PRD.md) for the user, source geography rules, model comparisons, capacity inputs, and limits.

## Planned public sources

- [CDC weekly hospital respiratory admissions by jurisdiction](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Admission-Levels-and-R/vdzy-6i9v)
- [CDC wastewater viral activity](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Viral-Activity-Level-for-SARS-CoV-2/atcp-73re)
- [NASA POWER Daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/)
- [EPA Air Quality System](https://aqs.epa.gov/aqsweb/documents/data_api.html)
