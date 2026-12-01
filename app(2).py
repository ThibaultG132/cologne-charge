from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from threading import Lock
import time
from zoneinfo import ZoneInfo

import altair as alt
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from catboost import CatBoostClassifier
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation

FOLDER = Path(__file__).resolve().parent
CENTER = (50.9386, 6.9561)
NEAREST_COUNT = 3
RECOMMENDATION_THRESHOLD = 0.75
SLOTS = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in (0, 30)]
ZONE = ZoneInfo("Europe/Berlin")

st.set_page_config(page_title="Cologne Charge", layout="wide")
st.markdown("""
<style>
.stApp {background:#faf7f2;color:#10223a}
[data-testid="stHeader"] {background:#faf7f2}
.block-container {max-width:1500px;padding-top:1.35rem;padding-bottom:1rem;padding-left:clamp(1rem,3.4vw,3.25rem);padding-right:clamp(1rem,3.4vw,3.25rem)}
h1,h2,h3 {color:#10223a;letter-spacing:-.035em}
h1 {font-size:clamp(1.8rem,3.2vw,2.9rem);font-weight:800;line-height:1.04;padding:0}
.brand {display:flex;align-items:center;justify-content:space-between;
  border-bottom:1px solid #d9dcd5;padding:0 0 .4rem;margin-bottom:.2rem;
  color:#10223a;font-size:1.55rem;font-weight:800}
.brand small {font-size:1rem;font-weight:500}
.bolt {display:inline-grid;place-items:center;background:#00843d;color:white;
  width:2.1rem;height:2.1rem;border-radius:50%;margin-right:.4rem}
button[kind="primary"],button[kind="primaryFormSubmit"] {
  background:#00843d!important;border-color:#00843d!important;color:white!important}
[class*="st-key-station-card-"] {background:#fff;border:1px solid #ced5d1;
  border-radius:10px;padding:.3rem .65rem;color:#10223a}
[class*="st-key-station-card-"] button {background:transparent;border:0;
  padding:0;color:#10223a;justify-content:flex-start;min-height:2rem;text-align:left}
[class*="st-key-station-card-"] button p {font-size:1.1rem;font-weight:750}
[class*="st-key-station-card-"] button:hover {color:#00843d}
[class*="st-key-station-card-"] [data-testid="stHorizontalBlock"] {gap:.5rem}
.rank {border-radius:100%;background:#00843d;color:white;width:2rem;
  height:2rem;display:grid;place-items:center;font-weight:700}
.chance {text-align:right;color:#00843d;font-size:1.45rem;font-weight:800}
.st-key-nearby-panel {background:#fffdf9}
iframe {border-radius:12px}
[data-testid="stVerticalBlock"] {gap:.5rem}
.st-key-nearby-panel h2, .st-key-nearby-panel h3 {padding:0;margin-bottom:.75rem}
[class*="st-key-station-card-"] [data-testid="stVerticalBlock"] {gap:.1rem}
@media(max-width:600px){.brand small{display:none}}
</style>
<div class="brand"><span><span class="bolt">ϟ</span>Cologne Charge</span>
<small>EV charging forecast</small></div>
""", unsafe_allow_html=True)
st.title("Find EV charging near you")
st.write("See which stations are likely to have a free charging point when you arrive.")


@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model(str(FOLDER / "cologne_model.cbm"))
    return model


@st.cache_data
def load_stations():
    stations = pd.read_csv(FOLDER / "station_details.csv", dtype={"station_id": str})
    for name in ("latitude", "longitude"):
        stations[name] = pd.to_numeric(stations[name], errors="coerce")
    valid = stations.latitude.between(-90, 90) & stations.longitude.between(-180, 180)
    return stations.loc[valid & stations.station_id.notna()].drop_duplicates("station_id")


@st.cache_resource
def search_lock():
    return Lock()


@st.cache_data(ttl=86400, max_entries=500)
def find_address(address):
    with search_lock():
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": address + ", Köln, Germany", "format": "jsonv2",
                        "countrycodes": "de", "viewbox": "6.70,51.10,7.21,50.80",
                        "bounded": 1, "limit": 5, "addressdetails": 1},
                headers={"User-Agent": "CologneCharge-Streamlit/1.0 (local address search)"},
                timeout=12,
            )
            response.raise_for_status()
            return response.json()
        finally:
            time.sleep(1)


def distance_m(stations, origin):
    lat, lon = np.radians(origin)
    station_lat = np.radians(stations["latitude"])
    station_lon = np.radians(stations["longitude"])
    a = (np.sin((station_lat - lat) / 2) ** 2
         + np.cos(lat) * np.cos(station_lat) * np.sin((station_lon - lon) / 2) ** 2)
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a.clip(0, 1)))


try:
    model = load_model()
    stations = load_stations()
except (OSError, ValueError, KeyError, RuntimeError) as error:
    st.error(f"Could not load your model or station data. {error}")
    st.stop()

features = model.feature_names_
dynamic = {"weekday", "hour", "minute"}
supported = dynamic | {"station_id", "latitude", "longitude", "total",
                       "nearest_station_m", "nearby_stations_500m"}
missing = set(features) - (set(stations.columns) | dynamic)
unsupported = set(features) - supported
if missing or unsupported:
    st.error("This app needs the station-and-time model. "
             f"Features requiring different inputs: {', '.join(sorted(missing | unsupported))}")
    st.stop()
if stations.empty:
    st.error("No stations with valid coordinates were found in station_details.csv.")
    st.stop()

state = st.session_state
state.setdefault("origin", CENTER)
state.setdefault("origin_label", "Cologne city centre")

address_col = st.container()
with st.expander("Use my location"):
    position = streamlit_geolocation()
    if position and position.get("latitude") is not None and position.get("longitude") is not None:
        if st.button("Search near my location"):
            state.origin = (position["latitude"], position["longitude"])
            state.origin_label = "My location"
            state.picking_location = False
            state.pop("address_matches", None)
            st.rerun()
with address_col:
    with st.form("address_search", border=False):
        input_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
        address = input_col.text_input("Address in Cologne", placeholder="Neumarkt 2, 50667 Köln")
        search = button_col.form_submit_button("Search", type="primary", width="stretch")
    if search and address.strip():
        try:
            state.address_matches = find_address(" ".join(address.split()))
            if not state.address_matches:
                st.warning("No address found. Try adding the street number or postcode.")
        except (requests.RequestException, ValueError):
            state.address_matches = []
            st.warning("Address search is temporarily unavailable.")
    matches = state.get("address_matches", [])
    if matches:
        chosen = st.selectbox("Address match", range(len(matches)),
                              format_func=lambda i: matches[i]["display_name"])
        match = matches[chosen]
        match_id = match["place_id"]
        if (search or state.get("last_address_match") != match_id):
            state.last_address_match = match_id
            state.origin = (float(match["lat"]), float(match["lon"]))
            state.origin_label = ", ".join(match["display_name"].split(", ")[:2])
            state.picking_location = False

now = datetime.now(ZONE)
week_start = now.date()
week_end = week_start + timedelta(days=6)
timing = st.radio("Arrival", ["Now", "In 30 min", "Pick a time"], horizontal=True)
target_time = now + timedelta(minutes=30 if timing == "In 30 min" else 0)
day = target_time.date()
arrival = SLOTS[target_time.hour * 2 + target_time.minute // 30]
if timing == "Pick a time":
    day = st.date_input("Arrival date", week_start, min_value=week_start, max_value=week_end)
    choices = SLOTS if day > week_start else [slot for slot in SLOTS if slot >= now.strftime("%H:%M")]
    if not choices:
        st.info("Select tomorrow for the next arrival slot.")
        st.stop()
    arrival = st.selectbox("Arrival time", choices)
else:
    st.caption(f"Showing the half-hour forecast starting at {arrival}, {day:%a %d %b}.")
radius = st.select_slider("Search radius", options=[0.5, 1, 2, 5, 10], value=2, format_func=lambda x: f"{x:g} km")
pick_col = st.container()
picking = state.get("picking_location", False)
with pick_col:
    st.markdown("**Map location**")
    if st.button(
        "Cancel map selection" if picking else "Pick on map",
        key="pick-location", width="stretch",
    ):
        state.picking_location = not picking
        st.rerun()

hour, minute = map(int, arrival.split(":"))

ranked = stations.assign(weekday=day.weekday() + 1, hour=hour, minute=minute)
ranked["distance_m"] = distance_m(ranked, state.origin)
positive = list(model.classes_).index(1)
ranked["probability"] = model.predict_proba(ranked[features])[:, positive]
nearby = ranked.loc[ranked.distance_m <= radius * 1000]
nearest = nearby.sort_values(["probability", "distance_m"], ascending=[False, True]).head(NEAREST_COUNT)
shown = nearest

def station_card(row, rank):
    distance = f"{row.distance_m:.0f} m" if row.distance_m < 1000 else f"{row.distance_m / 1000:.1f} km"
    with st.container(key=f"station-card-{row.station_id}"):
        badge, details, percentage = st.columns([1, 5, 2], vertical_alignment="center")
        badge.markdown(f'<span class="rank">{rank}</span>', unsafe_allow_html=True)
        with details:
            label = next((str(value) for value in (getattr(row, "name", None), getattr(row, "address", None)) if pd.notna(value) and value), f"Charging station {rank}")
            if st.button(label, key=f"card-{row.station_id}", width="stretch"):
                state.selected_station = row.station_id
            st.caption(f"{distance} away · {row.total:g} points")
            st.link_button("Directions", f"https://www.google.com/maps/dir/?api=1&destination={row.latitude},{row.longitude}")
        percentage.markdown(f'<div class="chance">{row.probability:.1%}</div>', unsafe_allow_html=True)


list_col, map_col = st.tabs(["Nearby stations", "Map"])
with list_col:
    with st.container(border=True, key="nearby-panel"):
        st.subheader("Best chance nearby")
        st.caption("Ranked by chance of a free point. Distances are straight-line.")
        for rank, row in enumerate(nearest.itertuples(index=False), start=1):
            station_card(row, rank)
        if nearest.empty:
            st.info("No stations within this radius. Increase the radius or choose another address.")

with map_col:
    if picking:
        st.caption("Click an empty spot on the map to drop your pin.")
    charging_map = folium.Map(location=state.origin, zoom_start=13)
    origin_tooltip = escape(state.origin_label).replace("`", "&#96;").replace("$", "&#36;")
    folium.Marker(state.origin, tooltip=origin_tooltip,
                  icon=folium.Icon(color="darkblue")).add_to(charging_map)
    tooltip_ids = {}
    station_by_location = {}
    highlighted_ids = set(shown.station_id)
    for row in ranked.sort_values("probability", ascending=False).itertuples(index=False):
        if row.station_id in highlighted_ids:
            continue
        coords = (round(row.latitude, 6), round(row.longitude, 6))
        station_by_location.setdefault(coords, row.station_id)
        folium.Marker(
            [row.latitude, row.longitude],
            tooltip=f"Charging station · {row.probability:.1%} chance",
            title="Charging station",
            bubbling_mouse_events=False,
            icon=folium.DivIcon(
                class_name="charging-dot",
                icon_size=(9, 9), icon_anchor=(4, 4),
                html='<div style="width:9px;height:9px;border-radius:50%;'
                     'background:#00843d;border:1px solid white;box-shadow:0 0 2px #153c2b"></div>',
            ),
        ).add_to(charging_map)
    for rank, row in enumerate(shown.itertuples(index=False), start=1):
        label = rank if rank <= len(nearest) else "+"
        tooltip = "Recommended station" if label == "+" else f"Nearby station {rank}"
        tooltip_ids[tooltip] = row.station_id
        folium.Marker(
            [row.latitude, row.longitude],
            tooltip=folium.Tooltip(escape(tooltip)),
            popup=folium.Popup(f"{row.probability:.1%} chance of a free point"),
            bubbling_mouse_events=False,
            icon=folium.DivIcon(
                icon_size=(36, 36), icon_anchor=(18, 34),
                html=f'<div style="background:#00843d;color:white;border:2px solid white;'
                     f'border-radius:50% 50% 50% 0;transform:rotate(-45deg);'
                     f'width:34px;height:34px;display:grid;place-items:center;'
                     f'font-weight:bold;box-shadow:0 2px 6px #1a372a50">'
                     f'<span style="transform:rotate(45deg)">{label}</span></div>',
            ),
        ).add_to(charging_map)
    framed = ranked if state.origin_label == "Cologne city centre" else shown
    charging_map.fit_bounds([state.origin, *framed[["latitude", "longitude"]].values.tolist()],
                            max_zoom=16, padding=(28, 28))
    map_event = st_folium(
        charging_map, height=470, use_container_width=True, key="charging_map",
        returned_objects=[
            "last_clicked", "last_object_clicked", "last_object_clicked_count",
            "last_object_clicked_tooltip",
        ],
    ) or {}
    clicked_marker = map_event.get("last_object_clicked")
    marker_coords = (
        (round(clicked_marker["lat"], 6), round(clicked_marker["lng"], 6))
        if clicked_marker else None
    )
    marker_tooltip = (map_event.get("last_object_clicked_tooltip") or "").strip()
    marker_click = (map_event.get("last_object_clicked_count"), marker_tooltip, marker_coords)
    clicked_station = tooltip_ids.get(marker_tooltip)
    if clicked_station is None and marker_tooltip.startswith("Charging station ·"):
        clicked_station = station_by_location.get(marker_coords)
    background_click = map_event.get("last_clicked")
    marker_changed = marker_click != state.get("last_marker_click")
    background_changed = background_click != state.get("last_background_click")
    state.last_marker_click = marker_click
    state.last_background_click = background_click
    if marker_changed and clicked_station is not None:
        state.selected_station = clicked_station
    elif picking and background_changed and background_click:
        coords = (background_click["lat"], background_click["lng"])
        state.origin = coords
        state.origin_label = f"Map pin ({coords[0]:.4f}, {coords[1]:.4f})"
        state.picking_location = False
        state.pop("selected_station", None)
        st.rerun()

selected = state.pop("selected_station", None)
if selected in set(ranked.station_id):
    @st.dialog("Charging station forecast", width="large")
    def show_daily_forecast():
        station = ranked.loc[ranked.station_id.eq(selected)].iloc[0]
        day_tab, week_tab = st.tabs(["Selected day", "Next 7 days"])
        with day_tab:
            daily = pd.DataFrame([station.to_dict()] * len(SLOTS))
            daily["hour"] = [slot // 2 for slot in range(len(SLOTS))]
            daily["minute"] = [slot % 2 * 30 for slot in range(len(SLOTS))]
            daily["time"] = SLOTS
            daily["slot"] = range(len(SLOTS))
            daily["probability"] = model.predict_proba(daily[features])[:, positive]
            average = daily["probability"].mean()
            st.caption(f"{day:%d %B %Y} · Cologne local time")
            arrival_col, average_col = st.columns(2)
            arrival_col.metric(f"Chance at {arrival}", f"{station.probability:.1%}")
            average_col.metric("Daily average", f"{average:.1%}")
            line = alt.Chart(daily).mark_line(color="#00843d", strokeWidth=3, point=True).encode(
                x=alt.X("slot:Q", title="Cologne local time", scale=alt.Scale(domain=[0, 47]),
                        axis=alt.Axis(values=[0, 8, 16, 24, 32, 40, 47],
                                      labelExpr="datum.value == 47 ? '23:30' : format(datum.value / 2, '02d') + ':00'")),
                y=alt.Y("probability:Q", title="Chance of a free point",
                        scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("time:N", title="Time"),
                         alt.Tooltip("probability:Q", title="Chance of a free point", format=".1%")],
            )
            marker = alt.Chart(daily.loc[daily.time.eq(arrival)]).mark_rule(color="#53667a", strokeDash=[4, 4]).encode(x="slot:Q")
            average_line = alt.Chart(pd.DataFrame({"average": [average]})).mark_rule(
                color="#a66a21", strokeDash=[6, 4]
            ).encode(y="average:Q", tooltip=[alt.Tooltip("average:Q", title="Daily average", format=".1%")])
            st.altair_chart((line + marker + average_line).properties(height=285), width="stretch")
            st.caption("Dashed orange line shows the average of the 48 half-hour predictions.")

        with week_tab:
            days = pd.date_range(week_start, week_end, freq="D")
            weekly = pd.DataFrame([station.to_dict()] * len(days))
            weekly["date_label"] = days.strftime("%a %d %b")
            weekly["weekday"] = days.day_of_week + 1
            weekly["hour"] = hour
            weekly["minute"] = minute
            weekly["probability"] = model.predict_proba(weekly[features])[:, positive]

            st.caption(f"Chance of a free point at {arrival} Cologne time each day.")
            chart = alt.Chart(weekly).mark_line(color="#00843d", point=True).encode(
                x=alt.X("date_label:O", title=None, sort=weekly["date_label"].tolist(),
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("probability:Q", title="Chance of a free point",
                        scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=[
                    alt.Tooltip("date_label:N", title="Date"),
                    alt.Tooltip("probability:Q", title="Chance", format=".1%"),
                ],
            ).properties(height=275)
            st.altair_chart(chart, width="stretch")

    show_daily_forecast()

st.caption("Historical forecast for at least one free point per station. Distances are straight-line. "
           "Weekly patterns are based on historical observations. Station data: chargemyride.live and Bundesnetzagentur. Address search: © OpenStreetMap contributors.")
