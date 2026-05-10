from __future__ import annotations

from functools import lru_cache
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import pycountry
import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dcc, html, callback_context, no_update


JHU_CONFIRMED_URL = (
    "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
    "csse_covid_19_data/csse_covid_19_time_series/"
    "time_series_covid19_confirmed_global.csv"
)
JHU_DEATHS_URL = (
    "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
    "csse_covid_19_data/csse_covid_19_time_series/"
    "time_series_covid19_deaths_global.csv"
)
JHU_RECOVERED_URL = (
    "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
    "csse_covid_19_data/csse_covid_19_time_series/"
    "time_series_covid19_recovered_global.csv"
)
OWID_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"

DATE_EXCLUDE = {"Province/State", "Country/Region", "Lat", "Long"}
NAV_ITEMS = [
    ("overview", "Overview", "bi bi-globe2"),
    ("spread", "Spread Analysis", "bi bi-graph-up"),
    ("country", "Country Intelligence", "bi bi-geo-alt"),
    ("vaccination", "Vaccination Systems", "bi bi-shield-check"),
    ("healthcare", "Healthcare Pressure", "bi bi-hospital"),
    ("prediction", "Prediction Lab", "bi bi-sliders"),
    ("replay", "Timeline Replay", "bi bi-play-btn"),
    ("ai", "AI Insights", "bi bi-stars"),
]

COUNTRY_ALIASES = {
    "US": "USA",
    "Korea, South": "KOR",
    "Taiwan*": "TWN",
    "Burma": "MMR",
    "Congo (Brazzaville)": "COG",
    "Congo (Kinshasa)": "COD",
    "Cote d'Ivoire": "CIV",
    "Holy See": "VAT",
    "Iran": "IRN",
    "Laos": "LAO",
    "Russia": "RUS",
    "Syria": "SYR",
    "Vietnam": "VNM",
    "West Bank and Gaza": "PSE",
}


def empty_time_series() -> pd.DataFrame:
    return pd.DataFrame()


def empty_owid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "location",
            "date",
            "population",
            "total_cases",
            "total_deaths",
            "people_vaccinated_per_hundred",
            "people_fully_vaccinated_per_hundred",
            "total_boosters_per_hundred",
            "new_cases_smoothed",
            "new_deaths_smoothed",
            "hosp_patients_per_million",
            "icu_patients_per_million",
            "stringency_index",
        ]
    )


@lru_cache(maxsize=1)
def load_time_series(url: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(url)
        date_columns = [column for column in df.columns if column not in DATE_EXCLUDE]
        grouped = df.groupby("Country/Region", as_index=True)[date_columns].sum()
        grouped.columns = pd.to_datetime(grouped.columns)
        return grouped.sort_index(axis=1)
    except (OSError, URLError, ValueError, KeyError):
        return empty_time_series()


@lru_cache(maxsize=1)
def load_owid_data() -> pd.DataFrame:
    usecols = [
        "location",
        "date",
        "population",
        "total_cases",
        "total_deaths",
        "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred",
        "total_boosters_per_hundred",
        "new_cases_smoothed",
        "new_deaths_smoothed",
        "hosp_patients_per_million",
        "icu_patients_per_million",
        "stringency_index",
    ]
    try:
        df = pd.read_csv(OWID_URL, usecols=usecols, parse_dates=["date"])
        return df
    except (OSError, URLError, ValueError):
        return empty_owid_frame()


@lru_cache(maxsize=1)
def load_datasets() -> dict[str, pd.DataFrame]:
    return {
        "confirmed": load_time_series(JHU_CONFIRMED_URL),
        "deaths": load_time_series(JHU_DEATHS_URL),
        "recovered": load_time_series(JHU_RECOVERED_URL),
        "owid": load_owid_data(),
    }


def to_country_code(country_name: str) -> str | None:
    alias = COUNTRY_ALIASES.get(country_name)
    if alias:
        return alias
    try:
        return pycountry.countries.lookup(country_name).alpha_3
    except LookupError:
        return None


def build_country_lookup(index: pd.Index) -> dict[str, str]:
    lookup = {}
    for country in index:
        code = to_country_code(country)
        if code:
            lookup[country] = code
    return lookup


def series_to_date_list(series_df: pd.DataFrame) -> list[pd.Timestamp]:
    return list(series_df.columns)


def latest_frame(series_df: pd.DataFrame, end_idx: int) -> pd.Series:
    return series_df.iloc[:, end_idx]


def pct_change(series: pd.Series) -> float:
    if len(series) < 2 or series.iloc[-2] == 0:
        return 0.0
    return ((series.iloc[-1] - series.iloc[-2]) / series.iloc[-2]) * 100.0


def fmt_num(value: float | int | np.floating) -> str:
    return f"{int(round(float(value))):,}"


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def mini_sparkline(series: pd.Series, color: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=list(range(len(series))), y=series.values, mode="lines", line={"color": color, "width": 2}, hoverinfo="skip"))
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, showarrow=False, font={"size": 16, "color": "#94a3b8"})
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    return fig


def offline_page(title: str, message: str) -> html.Div:
    return html.Div(
        [
            html.Div(title, className="page-eyebrow"),
            html.H1("Data unavailable", className="page-title"),
            html.Div(message, className="page-subtitle"),
            dcc.Graph(figure=empty_figure(message), className="chart-panel"),
        ],
        className="page-stack",
    )


def metric_figure(series_df: pd.DataFrame, country: str, title: str, color: str) -> go.Figure:
    series = series_df.loc[country]
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, mode="lines", line={"color": color, "width": 3}, fill="tozeroy", fillcolor="rgba(34,211,238,0.12)"))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"},
        xaxis={"gridcolor": "rgba(148,163,184,0.12)", "showspikes": True},
        yaxis={"gridcolor": "rgba(148,163,184,0.12)", "showspikes": True},
        hovermode="x unified",
    )
    return fig


def build_choropleth(series_df: pd.DataFrame, end_idx: int, title: str) -> go.Figure:
    latest = series_df.iloc[:, end_idx]
    lookup = build_country_lookup(series_df.index)
    rows = [(country, latest.loc[country], lookup.get(country)) for country in series_df.index]
    rows = [row for row in rows if row[2]]
    fig = go.Figure(
        go.Choropleth(
            locations=[row[2] for row in rows],
            z=[row[1] for row in rows],
            text=[row[0] for row in rows],
            colorscale=[[0, "#0f172a"], [0.3, "#155e75"], [0.65, "#0ea5e9"], [1, "#f59e0b"]],
            marker_line_color="rgba(255,255,255,0.16)",
            marker_line_width=0.4,
            colorbar={"title": title},
            hovertemplate="<b>%{text}</b><br>Cases: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        geo={
            "projection_type": "natural earth",
            "showframe": False,
            "showcoastlines": False,
            "showland": True,
            "landcolor": "#111827",
            "bgcolor": "rgba(0,0,0,0)",
        },
        font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"},
    )
    return fig


def build_top_bars(series_df: pd.DataFrame, end_idx: int, title: str) -> go.Figure:
    latest = series_df.iloc[:, end_idx].sort_values(ascending=False).head(12)
    latest = latest.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=latest.values,
        y=latest.index,
        orientation="h",
        marker={"color": latest.values, "colorscale": [[0, "#134e4a"], [0.6, "#0ea5e9"], [1, "#f59e0b"]]},
        hovertemplate="<b>%{y}</b><br>Cases: %{x:,}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark",
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"},
        xaxis={"gridcolor": "rgba(148,163,184,0.12)"},
        yaxis={"gridcolor": "rgba(148,163,184,0.05)"},
    )
    return fig


def build_heatmap(series_df: pd.DataFrame, countries: list[str], title: str) -> go.Figure:
    subset = series_df.loc[[country for country in countries if country in series_df.index]].tail(8)
    if subset.empty:
        return empty_figure("Select countries to compare")
    z = subset.values
    fig = go.Figure(go.Heatmap(z=z, x=[column.strftime("%b %Y") for column in subset.columns], y=subset.index, colorscale=[[0, "#0f172a"], [0.4, "#155e75"], [0.8, "#0ea5e9"], [1, "#f59e0b"]], hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>"))
    fig.update_layout(
        template="plotly_dark",
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"},
    )
    return fig


def build_sidebar(active: str, selected_country: str) -> html.Div:
    items = []
    for key, label, icon in NAV_ITEMS:
        items.append(
            dbc.NavLink(
                [html.I(className=icon), html.Span(label)],
                href=f"#{key}",
                active=(key == active),
                className="sidebar-link",
            )
        )
    return html.Div(
        [
            html.Div(
                [
                    html.Div("COVID-19", className="sidebar-brand"),
                    html.Div("Global intelligence dashboard", className="sidebar-subtitle"),
                ],
                className="brand-block",
            ),
            html.Div(items, className="sidebar-nav"),
            html.Div(
                [
                    html.Div("Country focus", className="sidebar-label"),
                    dcc.Dropdown(
                        id="global-country",
                        options=state["options"],
                        value=selected_country,
                        clearable=False,
                        searchable=True,
                        className="sidebar-country",
                    ),
                ],
                className="sidebar-filter",
            ),
            html.Div(
                [
                    html.Div("System status", className="sidebar-label"),
                    html.Div([html.Span(className="status-dot"), html.Span("Live data connected")], className="status-row"),
                    html.Div("JHU + OWID sources", className="sidebar-meta"),
                ],
                className="sidebar-footer",
            ),
        ],
        className="sidebar-shell",
        id="sidebar",
    )


def metric_card(title: str, value: str, delta: str, spark: pd.Series, accent: str) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(title, className="metric-title"),
                html.Div(value, className="metric-value"),
                html.Div(delta, className="metric-delta"),
                dcc.Graph(figure=mini_sparkline(spark, accent), config={"displayModeBar": False}, className="sparkline"),
            ]
        ),
        className="metric-card glow-card",
    )


def narrative_sentence(series_df: pd.DataFrame, country: str) -> str:
    series = series_df.loc[country]
    recent = series.tail(30)
    slope = recent.iloc[-1] - recent.iloc[0]
    if slope > 0:
        mood = "accelerating"
    elif slope < 0:
        mood = "cooling"
    else:
        mood = "flattening"
    return f"{country} is {mood} over the last 30 days with a net change of {fmt_num(slope)} cases."


def countries_options(series_df: pd.DataFrame) -> list[dict[str, str]]:
    if series_df.empty or series_df.shape[1] == 0:
        return [{"label": "Global", "value": "Global"}]
    top = series_df.iloc[:, -1].sort_values(ascending=False)
    return [{"label": country, "value": country} for country in top.index]


@lru_cache(maxsize=1)
def initial_state():
    datasets = load_datasets()
    confirmed = datasets["confirmed"]
    deaths = datasets["deaths"]
    recovered = datasets["recovered"]
    owid = datasets["owid"]
    has_data = not confirmed.empty and confirmed.shape[1] > 0
    latest_idx = confirmed.shape[1] - 1 if has_data else 0
    latest_date = confirmed.columns[latest_idx] if has_data else pd.Timestamp.utcnow()
    all_countries = list(confirmed.index) if has_data else ["Global"]
    options = countries_options(confirmed)
    default_countries = [option["value"] for option in options[:4]] or ["Global"]
    if has_data:
        country = "India" if "India" in confirmed.index else options[0]["value"]
    else:
        country = "Global"
    return {
        "datasets": datasets,
        "confirmed": confirmed,
        "deaths": deaths,
        "recovered": recovered,
        "owid": owid,
        "latest_idx": latest_idx,
        "latest_date": latest_date,
        "options": options,
        "default_countries": default_countries,
        "default_country": country,
        "all_countries": all_countries,
        "has_data": has_data,
    }


state = initial_state()
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True,
)
app.title = "COVID-19 Global Intelligence"
server = app.server

app.layout = html.Div(
    [
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="sidebar-collapsed", data=False),
        dcc.Store(id="timeline-step", data=state["latest_idx"]),
        html.Button("☰", id="sidebar-toggle", className="sidebar-toggle"),
        html.Div(build_sidebar("overview", state["default_country"]), id="sidebar-container"),
        html.Main(id="page-content", className="content-shell"),
    ],
    className="app-shell",
)


def overview_page(country: str):
    if not state["has_data"]:
        return offline_page("Overview", "The remote Johns Hopkins and OWID datasets could not be loaded in this environment.")
    confirmed = state["confirmed"]
    deaths = state["deaths"]
    recovered = state["recovered"]
    latest_idx = state["latest_idx"]
    latest_date = state["latest_date"]
    global_cases = confirmed.iloc[:, latest_idx].sum()
    global_deaths = deaths.iloc[:, latest_idx].sum()
    global_recovered = recovered.iloc[:, latest_idx].sum()
    active_cases = max(global_cases - global_deaths - global_recovered, 0)
    recovery_rate = (global_recovered / global_cases * 100.0) if global_cases else 0.0
    vaccination_rate = 0.0
    return html.Div(
        [
            html.Div(
                [
                    html.Div("Overview", className="page-eyebrow"),
                    html.H1("Global COVID-19 Intelligence", className="page-title"),
                    html.Div(f"Latest signal date: {latest_date.strftime('%d %b %Y')}", className="page-subtitle"),
                ],
                className="hero-block",
            ),
            html.Div(
                [
                    metric_card("Total Cases", fmt_num(global_cases), f"+{fmt_pct(pct_change(confirmed.iloc[:, latest_idx].tail(2)))} vs previous day", confirmed.iloc[:, : min(60, confirmed.shape[1])].sum(axis=0).tail(20), "#22d3ee"),
                    metric_card("Total Deaths", fmt_num(global_deaths), f"+{fmt_pct(pct_change(deaths.iloc[:, latest_idx].tail(2)))} vs previous day", deaths.iloc[:, : min(60, deaths.shape[1])].sum(axis=0).tail(20), "#f97316"),
                    metric_card("Recovery Rate", fmt_pct(recovery_rate), "Share of confirmed cases recovered", recovered.iloc[:, : min(60, recovered.shape[1])].sum(axis=0).tail(20), "#14b8a6"),
                    metric_card("Vaccination %", fmt_pct(vaccination_rate), "Placeholder for OWID coverage feed", pd.Series(np.linspace(0, 1, 20)), "#eab308"),
                    metric_card("Active Cases", fmt_num(active_cases), "Cases not yet resolved", pd.Series(confirmed.iloc[:, latest_idx].values[-20:]), "#fb7185"),
                ],
                className="metric-grid",
            ),
            html.Div(
                [
                    dcc.Graph(id="overview-map", figure=build_choropleth(confirmed, latest_idx, "Confirmed cases"), className="chart-panel"),
                    dcc.Graph(id="overview-topbars", figure=build_top_bars(confirmed, latest_idx, "Top countries by confirmed cases"), className="chart-panel"),
                ],
                className="two-col-grid",
            ),
            html.Div(
                [
                    dcc.Graph(id="overview-wave", figure=build_heatmap(confirmed, [country] + state["default_countries"][:3], "Recent spread comparison"), className="chart-panel"),
                    dcc.Graph(id="overview-trend", figure=metric_figure(confirmed, country, f"{country} infection timeline", "#22d3ee"), className="chart-panel"),
                ],
                className="two-col-grid",
            ),
        ],
        className="page-stack",
    )


def spread_page(country: str):
    if not state["has_data"]:
        return offline_page("Spread Analysis", "The spread module needs live JHU case data to render its linked charts.")
    countries = [country] + [item for item in state["default_countries"] if item != country]
    confirmed = state["confirmed"]
    return html.Div(
        [
            html.H1("Spread Analysis", className="page-title"),
            html.Div("Compare transmission curves, cross-country spread intensity, and regional momentum.", className="page-subtitle"),
            dcc.Graph(figure=build_heatmap(confirmed, countries, "Spread intensity heatmap"), className="chart-panel"),
            dcc.Graph(figure=build_top_bars(confirmed, state["latest_idx"], "Global spread ranking"), className="chart-panel"),
        ],
        className="page-stack",
    )


def country_page(country: str):
    if not state["has_data"]:
        return offline_page("Country Intelligence", "Country-level analysis is available once the JHU time-series loads successfully.")
    confirmed = state["confirmed"]
    deaths = state["deaths"]
    recovered = state["recovered"]
    country = country if country in confirmed.index else state["default_country"]
    latest_cases = confirmed.loc[country].iloc[-1]
    latest_deaths = deaths.loc[country].iloc[-1]
    latest_recovered = recovered.loc[country].iloc[-1]
    recovery_rate = (latest_recovered / latest_cases * 100.0) if latest_cases else 0.0
    return html.Div(
        [
            html.H1(f"{country.upper()} - Outbreak Analysis", className="page-title"),
            html.Div(narrative_sentence(confirmed, country), className="page-subtitle"),
            html.Div(
                [
                    metric_card("Cases", fmt_num(latest_cases), "Current confirmed total", confirmed.loc[country].tail(20), "#22d3ee"),
                    metric_card("Deaths", fmt_num(latest_deaths), "Current mortality total", deaths.loc[country].tail(20), "#f97316"),
                    metric_card("Recovery Rate", fmt_pct(recovery_rate), "Recovered over confirmed", recovered.loc[country].tail(20), "#14b8a6"),
                    metric_card("Wave Pressure", fmt_num(max(latest_cases - latest_recovered - latest_deaths, 0)), "Proxy active cases", confirmed.loc[country].tail(20), "#fb7185"),
                ],
                className="metric-grid",
            ),
            dcc.Graph(figure=metric_figure(confirmed, country, f"{country} infection timeline", "#22d3ee"), className="chart-panel"),
            dcc.Graph(figure=metric_figure(deaths, country, f"{country} mortality timeline", "#f97316"), className="chart-panel"),
            dcc.Graph(figure=metric_figure(recovered, country, f"{country} recovery timeline", "#14b8a6"), className="chart-panel"),
        ],
        className="page-stack",
    )


def vaccination_page(country: str):
    if state["owid"].empty:
        return offline_page("Vaccination Systems", "The OWID vaccination feed could not be loaded, so this module is currently offline.")
    owid = state["owid"]
    country_df = owid[owid["location"] == country].copy()
    if country_df.empty:
        return html.Div([html.H1("Vaccination Systems", className="page-title"), html.Div("No vaccination feed available for the selected country.", className="page-subtitle")])
    country_df = country_df.sort_values("date")
    latest = country_df.iloc[-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=country_df["date"], y=country_df["people_vaccinated_per_hundred"], mode="lines", name="Vaccinated %", line={"color": "#22d3ee", "width": 3}))
    fig.add_trace(go.Scatter(x=country_df["date"], y=country_df["people_fully_vaccinated_per_hundred"], mode="lines", name="Fully vaccinated %", line={"color": "#14b8a6", "width": 3}))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 10, "t": 45, "b": 10}, font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"}, title=f"{country} vaccination rollout")
    return html.Div(
        [
            html.H1("Vaccination Systems", className="page-title"),
            html.Div(f"Latest full coverage: {fmt_pct(latest.get('people_fully_vaccinated_per_hundred') or 0)}", className="page-subtitle"),
            dcc.Graph(figure=fig, className="chart-panel"),
        ],
        className="page-stack",
    )


def healthcare_page(country: str):
    if state["owid"].empty:
        return offline_page("Healthcare Pressure", "The OWID healthcare pressure feed could not be loaded, so this module is currently offline.")
    owid = state["owid"]
    country_df = owid[owid["location"] == country].sort_values("date")
    if country_df.empty:
        return html.Div([html.H1("Healthcare Pressure", className="page-title"), html.Div("No healthcare pressure feed available for the selected country.", className="page-subtitle")])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=country_df["date"], y=country_df["hosp_patients_per_million"], mode="lines", name="Hospital patients / million", line={"color": "#fb7185", "width": 3}))
    fig.add_trace(go.Scatter(x=country_df["date"], y=country_df["icu_patients_per_million"], mode="lines", name="ICU patients / million", line={"color": "#f97316", "width": 3}))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 10, "t": 45, "b": 10}, font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"}, title=f"{country} healthcare pressure")
    return html.Div([html.H1("Healthcare Pressure", className="page-title"), html.Div("Operational strain indicators using OWID proxies.", className="page-subtitle"), dcc.Graph(figure=fig, className="chart-panel")], className="page-stack")


def prediction_page(country: str):
    if not state["has_data"]:
        return offline_page("Prediction Lab", "The prediction module needs historical JHU case data before it can simulate future scenarios.")
    confirmed = state["confirmed"]
    country = country if country in confirmed.index else state["default_country"]
    base = confirmed.loc[country].tail(90)
    future_days = np.arange(1, 31)
    last_value = float(base.iloc[-1])
    vacc = 0.65
    mobility = 0.45
    mask = 0.70
    transmission = 0.18
    growth = transmission * (1.0 - 0.45 * vacc) * (1.0 - 0.35 * mask) * (0.65 + mobility)
    projected = last_value * ((1 + growth) ** future_days)
    lower = projected * 0.82
    upper = projected * 1.18
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=base.index, y=base.values, mode="lines", name="Historical", line={"color": "#22d3ee", "width": 3}))
    fig.add_trace(go.Scatter(x=[base.index[-1]] + [base.index[-1] + pd.Timedelta(days=int(day)) for day in future_days], y=[last_value] + list(projected), mode="lines", name="Projection", line={"color": "#f59e0b", "width": 3, "dash": "dash"}))
    fig.add_trace(go.Scatter(x=[base.index[-1]] + [base.index[-1] + pd.Timedelta(days=int(day)) for day in future_days], y=[last_value] + list(lower), mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[base.index[-1]] + [base.index[-1] + pd.Timedelta(days=int(day)) for day in future_days], y=[last_value] + list(upper), mode="lines", fill="tonexty", fillcolor="rgba(245,158,11,0.15)", line={"width": 0}, name="Confidence band"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 10, "t": 45, "b": 10}, font={"family": "Inter, IBM Plex Sans, sans-serif", "color": "#e5e7eb"}, title=f"{country} prediction lab")
    controls = dbc.Row(
        [
            dbc.Col(dbc.Card(dbc.CardBody([html.Div("Vaccination rate"), dcc.Slider(0, 1, 0.01, value=0.65, id="pred-vacc")]), className="control-card"), md=3),
            dbc.Col(dbc.Card(dbc.CardBody([html.Div("Mobility restriction"), dcc.Slider(0, 1, 0.01, value=0.45, id="pred-mobility")]), className="control-card"), md=3),
            dbc.Col(dbc.Card(dbc.CardBody([html.Div("Mask adoption"), dcc.Slider(0, 1, 0.01, value=0.70, id="pred-mask")]), className="control-card"), md=3),
            dbc.Col(dbc.Card(dbc.CardBody([html.Div("Transmission rate"), dcc.Slider(0.05, 0.5, 0.01, value=0.18, id="pred-transmission")]), className="control-card"), md=3),
        ],
        className="g-3",
    )
    return html.Div([html.H1("Prediction Lab", className="page-title"), html.Div("Simulation placeholder for future forecasting and intervention analysis.", className="page-subtitle"), controls, dcc.Graph(figure=fig, className="chart-panel")], className="page-stack")


def replay_page():
    if not state["has_data"]:
        return offline_page("Timeline Replay", "Replay mode needs the historical JHU timeline to animate the outbreak." )
    confirmed = state["confirmed"]
    idx = state["latest_idx"]
    marks = {0: confirmed.columns[0].strftime("%b %Y"), idx: confirmed.columns[idx].strftime("%b %Y")}
    return html.Div(
        [
            html.H1("Timeline Replay", className="page-title"),
            html.Div("Watch the pandemic unfold month by month with playback controls.", className="page-subtitle"),
            dbc.Row(
                [
                    dbc.Col(dbc.ButtonGroup([dbc.Button("Play", color="info", id="replay-play"), dbc.Button("Pause", color="secondary", id="replay-pause")]), md=4),
                    dbc.Col(dcc.Slider(0.25, 4.0, 0.25, value=1.0, id="replay-speed", marks={0.25: "0.25x", 1.0: "1x", 2.0: "2x", 4.0: "4x"}), md=4),
                    dbc.Col(dcc.Slider(0, idx, 1, value=idx, id="replay-step", marks=marks), md=4),
                ],
                className="g-3 mb-3",
            ),
            dcc.Graph(figure=build_choropleth(confirmed, idx, "Replay map"), className="chart-panel"),
        ],
        className="page-stack",
    )


def ai_page(country: str):
    if not state["has_data"]:
        return offline_page("AI Insights", "AI summaries will appear here once the historical data feed is available.")
    confirmed = state["confirmed"]
    country = country if country in confirmed.index else state["default_country"]
    narrative = narrative_sentence(confirmed, country)
    return html.Div(
        [
            html.H1("AI Insights", className="page-title"),
            html.Div("Architecture placeholder for anomaly detection and automated commentary.", className="page-subtitle"),
            dbc.Row(
                [
                    dbc.Col(dbc.Card(dbc.CardBody([html.Div("Trend summary"), html.P(narrative)]), className="insight-card"), md=4),
                    dbc.Col(dbc.Card(dbc.CardBody([html.Div("Anomaly detection"), html.P("Future model output slot for unusual signal detection.")]), className="insight-card"), md=4),
                    dbc.Col(dbc.Card(dbc.CardBody([html.Div("Comparative intelligence"), html.P("Future model output slot for country comparisons.")]), className="insight-card"), md=4),
                ],
                className="g-3",
            ),
        ],
        className="page-stack",
    )


def render_page(path: str, country: str) -> html.Div:
    slug = (path or "#overview").replace("#", "")
    if slug == "spread":
        return spread_page(country)
    if slug == "country":
        return country_page(country)
    if slug == "vaccination":
        return vaccination_page(country)
    if slug == "healthcare":
        return healthcare_page(country)
    if slug == "prediction":
        return prediction_page(country)
    if slug == "replay":
        return replay_page()
    if slug == "ai":
        return ai_page(country)
    return overview_page(country)


@app.callback(
    Output("sidebar-container", "children"),
    Output("page-content", "children"),
    Input("url", "hash"),
    Input("global-country", "value"),
    Input("sidebar-collapsed", "data"),
)
def route_content(hash_value, selected_country, collapsed):
    active = (hash_value or "#overview").replace("#", "")
    sidebar = build_sidebar(active, selected_country or state["default_country"])
    if collapsed:
        sidebar.className += " sidebar-collapsed"
    return sidebar, render_page(hash_value, selected_country or state["default_country"])


@app.callback(
    Output("sidebar-collapsed", "data"),
    Input("sidebar-toggle", "n_clicks"),
    State("sidebar-collapsed", "data"),
    prevent_initial_call=True,
)
def toggle_sidebar(n_clicks, collapsed):
    return not collapsed


if __name__ == "__main__":
    app.run(debug=True)
