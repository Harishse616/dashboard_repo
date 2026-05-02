# dashboard_repo

A Streamlit dashboard for exploring confirmed COVID-19 case trends worldwide with interactive filters, a choropleth map, and stacked visualizations.

## Features

- Date range slider for time-based exploration
- Country multiselect for comparing selected regions
- Top-10 summary chart for the latest date in the chosen range
- Time-series comparison for selected countries
- Interactive choropleth map with logarithmic color scaling
- Clean layout with separators, spacing, and a footer credit

## Data Source

The dashboard downloads the Johns Hopkins COVID-19 dataset through KaggleHub:

- `antgoldbloom/covid19-data-from-john-hopkins-university`

## Tech Stack

- Python
- Streamlit
- Pandas
- Altair
- Folium
- streamlit-folium
- KaggleHub

## Project Structure

- `dashboard.py` - main Streamlit application
- `README.md` - project overview and setup instructions
- `requirements.txt` - Python dependencies

## Setup

1. Create and activate a Python virtual environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run dashboard.py
```

## Notes

- The map and dataset are loaded from online sources, so an internet connection is required.
- If Streamlit shows a warning about `use_container_width`, the app still runs, but you can update those calls later for the newest Streamlit API.

## Credits

Created by Harish S.
