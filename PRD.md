# Respiratory Capacity Planner

## Product

A planning tool for hospital staff who coordinate beds, staffing, and other resources. It looks for likely rises and dips in respiratory admissions so teams can review where resources may be needed and where capacity could be redeployed.

## User and decision

**Primary user:** A hospital operations, bed-management, or staffing coordinator.

**Decision:** When should the hospital review its respiratory capacity plan, and which unit or service area may need more or fewer staffed beds and staff?

**Initial unit focus:** General inpatient / med-surg.

**Forecast scope:** One hospital’s med-surg unit per forecast.

Avoiding unnecessary staffing and capacity costs is an intended benefit. The project must measure forecast quality and planning outcomes before making financial-savings claims.

## Forecasts and signals

- Forecast COVID-19, influenza, and RSV admissions separately, at 1, 2, and 4 weeks ahead.
- Use public hospital respiratory admissions at the jurisdiction geography available in CDC data.
- Pair admissions history with wastewater trends where monitoring coverage is documented.
- Compare four nested models on a shared time-ordered backtest where the needed data overlap: (1) admissions-history baseline, (2) baseline plus wastewater, (3) baseline plus wastewater and NASA POWER weather, and (4) baseline plus wastewater, weather, and Open-Meteo/CAMS Global modeled PM2.5, PM10, and U.S. AQI.
- Aggregate wastewater and weather to the forecast jurisdiction for the model comparison; keep the local wastewater view separately labeled by monitoring catchment.
- Keep weather and air-quality features behind the scenes; planners do not enter them. Open-Meteo air quality is modeled rather than regulatory-monitor data and has a limited recent history in this integration; only score its feature on overlapping recent holdout weeks.
- Report performance separately by disease and forecast horizon. The key question is whether air-quality features improve forecasts beyond wastewater and weather. Show uncertainty and data limits; retain extra predictors only if held-out backtests support them.

## Geographic search

- Accept any U.S. ZIP code or state as a starting token.
- Resolve each dataset independently and report the actual geography, source date, and distance or coverage status where applicable.
- Use wastewater site service-area coverage when available. A nearby site must not be presented as covering a ZIP unless its service area supports that match.
- Show hospital admissions at the state or jurisdiction level that contains the ZIP. Never substitute a neighboring state’s series.
- If a source has no usable coverage, explain that instead of inventing a match. The live prototype resolves ZIP codes to their containing state and reports the geography available from each public source. Source coverage can still be absent or incomplete.

## Hospital data workflow

Hospitals may export similar summaries with different column names. The import flow will:

1. Offer a downloadable CSV template.
2. Let a planner map exported columns to the app’s standard fields.
3. Preview the interpreted rows and flag missing weeks per disease, duplicate week/disease/ZIP records (including duplicate totals), invalid disease labels, negative counts, and incomplete ZIP breakdowns. If ZIP counts are supplied, use one `ALL` row as the weekly total and compare it with the sum of ZIP rows; warn when the total is absent or the counts do not reconcile. A blank ZIP means unknown origin, not the total.
4. Accept aggregate historical weekly respiratory admissions by disease, with optional patient-origin ZIP counts to describe the hospital’s catchment and estimate its share of regional demand.
5. Accept optional weekly occupied med-surg beds (census) and weekly staffed med-surg bed counts. Weekly capacity may change over time.
6. Provide an on-screen form for a few manually entered weeks and a current staffed-bed count when that value is missing from the CSV.
7. Accept shorter history, but recommend at least 52 weeks and warn when a shorter series provides limited seasonal context.

Use aggregate counts only. Do not collect patient names, IDs, dates of birth, or individual-level records. Process imports locally in the prototype where feasible.

## Hospital-specific planning

Public jurisdiction forecasts do not reveal which hospital will receive each admission. When sufficient hospital history is supplied, estimate the hospital’s share from its own weekly admissions and optional ZIP distribution. The primary hospital-specific view compares projected med-surg occupancy with staffed-bed capacity when both census history and capacity data are available.

Show assumptions and ranges. Without enough local history or capacity inputs, keep the output at the public regional level and offer a clearly labeled scenario rather than a hospital-specific prediction. The planner makes the final resource decision.

Show an occupancy projection only when both occupancy/census history and staffed-bed capacity are available, either from the CSV or the form. If either is unavailable, show the admissions forecast alone. Do not silently infer capacity or census from admissions.

Staffing guidance is an optional what-if calculation using a ratio supplied by the hospital. Label it as an estimate, show the entered ratio, and do not provide a generic default or present the result as a staffing plan.

When occupancy data is available, use 85% of staffed med-surg beds as an editable starting threshold for a capacity-review flag. Present it as a planning reference, not a universal safe-occupancy standard; planners can replace it with their hospital’s threshold.

Show declining occupancy as a trend for resource-planning context, but do not create a low-occupancy alert in the MVP.

## MVP scope

- Live-data prototype with clear source labels and a Utah-first workflow.
- One hospital’s med-surg unit per forecast.
- U.S. ZIP/state search concept with per-source geography labels.
- 1-, 2-, and 4-week forecasts for COVID-19, influenza, and RSV.
- Nested forecast comparison: admissions-only baseline, then add wastewater, NASA POWER weather, and Open-Meteo/CAMS Global modeled air-quality features in sequence.
- Weather and air-quality data fetched internally; no planner input required.
- Guided CSV upload with template, column mapping, and validation preview.
- Optional ZIP-level aggregate counts plus manual hospital capacity inputs.
- Hospital-specific occupancy and staffing estimates only when sufficient local inputs exist.
- Optional staffing what-if using a hospital-provided ratio; no generic staffing ratio.
- An editable 85% staffed-bed occupancy threshold as a starting point for a capacity-review flag.
- Downward occupancy trends are visible; no low-occupancy alert is generated.

## Success criteria

- A planner can identify the geography and freshness of each signal and distinguish local indicators from jurisdiction-level admissions forecasts.
- Forecast error is reported separately for each disease and horizon against a simple baseline.
- The Open-Meteo experiment shows whether modeled air-quality features improve held-out predictions on recent weeks with matching source data; no lift means they remain excluded from the forecast.
- A planner can map a non-standard export, review validation messages, and correct data before use.
- Uploads under 52 weeks are accepted with a warning that seasonal context is limited; 52 weeks is recommended, not required.
- When occupancy and capacity inputs are present, the MVP shows projected occupancy against staffed beds; when either is missing, it falls back to the admissions forecast without an occupancy projection.
- If requested, staffing what-if output uses the hospital’s own ratio and is clearly labeled as an estimate.
- A planner can change the occupancy threshold; the default is clearly described as a reference rather than a universal rule.
- With hospital inputs, the tool shows how assumptions produce demand and occupancy ranges; without them, it does not imply facility-specific precision.
- Any financial impact is reported only after measured operational evaluation.

## Data sources

- [CDC Weekly Hospital Respiratory Admissions by Jurisdiction](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Admission-Levels-and-R/vdzy-6i9v)
- [CDC historical Weekly Hospital Respiratory Data metrics by jurisdiction](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy)
- [CDC wastewater viral activity](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Viral-Activity-Level-for-SARS-CoV-2/atcp-73re)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Copernicus Atmosphere Monitoring Service (CAMS)](https://atmosphere.copernicus.eu/)
- [NASA POWER Daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/)

## Occupancy threshold reference

- [Addressing overestimation and insensitivity in the 85% target for average bed occupancy](https://pubmed.ncbi.nlm.nih.gov/34219171/)
