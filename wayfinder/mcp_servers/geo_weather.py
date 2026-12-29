"""MCP server: geocoding and climate (Open-Meteo, free, no API key)."""
from __future__ import annotations

from .. import fakes
from ..mcp_compat import new_server
from ._common import OFFLINE, request_json, serve

mcp = new_server("wf-geo-weather")


def aggregate_daily(daily: dict) -> list[dict]:
    """Daily archive data -> 12 monthly normals (mean temp, rain, rainy days, sunshine)."""
    acc = {m: {"t": [], "tx": [], "rain": 0.0, "rainy": 0, "sun": [], "years": set()} for m in range(1, 13)}
    for i, day in enumerate(daily.get("time", [])):
        y, m = int(day[:4]), int(day[5:7])
        a = acc[m]
        tm = (daily.get("temperature_2m_mean") or [None] * (i + 1))[i]
        tx = (daily.get("temperature_2m_max") or [None] * (i + 1))[i]
        pr = (daily.get("precipitation_sum") or [None] * (i + 1))[i]
        sn = (daily.get("sunshine_duration") or [None] * (i + 1))[i]
        if tm is None:
            continue
        a["years"].add(y)
        a["t"].append(tm)
        if tx is not None:
            a["tx"].append(tx)
        if pr is not None:
            a["rain"] += pr
            a["rainy"] += 1 if pr >= 1.0 else 0
        if sn is not None:
            a["sun"].append(sn / 3600.0)
    out = []
    for m, a in acc.items():
        if not a["t"]:
            continue
        ny = max(1, len(a["years"]))
        out.append({"month": m, "temp_mean_c": round(sum(a["t"]) / len(a["t"]), 1),
                    "temp_max_c": round(sum(a["tx"]) / len(a["tx"]), 1) if a["tx"] else None,
                    "rain_mm": round(a["rain"] / ny), "rainy_days": round(a["rainy"] / ny, 1),
                    "sunshine_h": round(sum(a["sun"]) / len(a["sun"]), 1) if a["sun"] else None})
    return out


@mcp.tool()
async def geocode(query: str, count: int = 3) -> dict:
    """Find coordinates for a place name (Open-Meteo geocoding)."""
    if OFFLINE:
        return {"results": [{"name": query, "country": "Fixtureland", "country_code": "XX", "lat": 0.0, "lon": 0.0}]}
    d = await request_json("GET", "https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": query, "count": max(1, min(count, 10)), "language": "en", "format": "json"})
    return {"results": [{"name": r["name"], "country": r.get("country", ""), "country_code": r.get("country_code", ""),
                         "lat": r["latitude"], "lon": r["longitude"], "region": r.get("admin1", ""),
                         "timezone": r.get("timezone", "")} for r in d.get("results", [])]}


@mcp.tool()
async def climate_normals(lat: float, lon: float, start_year: int = 2015, end_year: int = 2024) -> dict:
    """Monthly climate normals (mean temperature, rain, rainy days, sunshine) from Open-Meteo historical data."""
    if OFFLINE:
        return fakes.fx_climate(lat, lon)
    d = await request_json("GET", "https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": round(lat, 3), "longitude": round(lon, 3), "start_date": f"{start_year}-01-01",
        "end_date": f"{end_year}-12-31", "timezone": "auto",
        "daily": "temperature_2m_mean,temperature_2m_max,precipitation_sum,sunshine_duration"})
    months = aggregate_daily(d.get("daily", {}))
    if not months:
        raise RuntimeError("no climate data returned")
    return {"lat": lat, "lon": lon, "years": f"{start_year}-{end_year}", "months": months,
            "source": "Open-Meteo historical weather (open-meteo.com)"}


@mcp.tool()
async def forecast(lat: float, lon: float, days: int = 7) -> dict:
    """Short-range daily forecast (Open-Meteo)."""
    if OFFLINE:
        return {"days": [{"date": f"day{i}", "tmax_c": 25.0, "tmin_c": 17.0, "rain_mm": 0.0} for i in range(days)]}
    d = await request_json("GET", "https://api.open-meteo.com/v1/forecast", params={
        "latitude": round(lat, 3), "longitude": round(lon, 3), "forecast_days": max(1, min(days, 16)),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "timezone": "auto"})
    x = d.get("daily", {})
    return {"days": [{"date": t, "tmax_c": x["temperature_2m_max"][i], "tmin_c": x["temperature_2m_min"][i],
                      "rain_mm": x["precipitation_sum"][i]} for i, t in enumerate(x.get("time", []))]}


if __name__ == "__main__":
    serve(mcp, 8101)
