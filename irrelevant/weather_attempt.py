# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 15:37:19 2026

@author: Brendan
"""


"""
Written by Claude
"""

def get_hourly_forecast(zip_code, days=7):
    import requests
    from datetime import date, timedelta
    geo = requests.get(f"https://api.zippopotam.us/us/{zip_code}").json()
    lat = geo["places"][0]["latitude"]
    lon = geo["places"][0]["longitude"]
    city = geo["places"][0]["place name"]

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ["temperature_2m", "precipitation", "windspeed_10m", "weathercode",'relativehumidity_2m'],
        "temperature_unit": "fahrenheit",
        "timezone": "America/New_York",
        "forecast_days": days
    }
    weather = requests.get(url, params=params).json()
    return city, weather["hourly"]

def get_hour(data, date_str, hour):
    target = f"{date_str}T{hour:02d}:00"
    idx = data["time"].index(target)
    return {key: data[key][idx] for key in data if key != "time"}, target

# Get tomorrow's date
tomorrow = (date.today() + timedelta(days=1)).isoformat()

city, data = get_hourly_forecast("10451")
result, ts = get_hour(data, tomorrow, 19)  # 19 = 7pm

print(f"Forecast for {city} on {ts}:")
print(f"  Temp:   {result['temperature_2m']}°F")
print(f"  Precip: {result['precipitation']}mm")
print(f"  Wind:   {result['windspeed_10m']}mph")
print(f"  Code:   {result['weathercode']} (WMO weather code)")

result['temperature_2m']
result['relativehumidity_2m']
#%% getting day or night for every game in sample

#%% using day/night infor to approximate temperature/humidity for any game
"""
since I haven't found an easy way to get exact game start times using pybaseball,
I will be using the day/night info to approxmiate temperature during the game.

Day - avg of 12pm-4pm
Night - avg of 7pm-10pm

"""
def get_historical_avg(zip_code, date_str, start_hour, end_hour):
    import requests
    geo = requests.get(f"https://api.zippopotam.us/us/{zip_code}").json()
    lat = geo["places"][0]["latitude"]
    lon = geo["places"][0]["longitude"]
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ["temperature_2m", "relativehumidity_2m"],
        "temperature_unit": "fahrenheit",
        "timezone": "auto",
        "start_date": date_str,
        "end_date": date_str}
    data = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params).json()["hourly"]
    rows = [
        {key: data[key][i] for key in data if key != "time"}
        for i, ts in enumerate(data["time"])
        if ts.startswith(date_str) and start_hour <= int(ts[11:13]) <= end_hour]
    return {key: round(sum(r[key] for r in rows) / len(rows), 1) for key in rows[0]}

import pandas as pd
game_times = pd.read_csv('gametimes.csv')
ids = pd.read_excel('HR_factors.xlsx')[['Stadium','zip','year']].drop_duplicates()
game_times = game_times.merge(ids,on=['Stadium','year'])
#game_times = game_times.query('zip >0').reset_index(drop=True) # removing toronto
#domes = ['AZ','HOU','MIA','MIL','SEA','TB','TEX','TOR']
#totals = pd.DataFrame()
totals = pd.read_csv('temps.csv')
for i in range(len(totals),len(game_times)):
    zc = game_times['zip'][i]
    date = game_times['game_date'][i]
    if zc == 2215:
        zc = '02215'
    if zc == 0: # toronto specific
        if int(date[6:7]) > 4:
            zc = '14174'
            if game_times['D/N'][i] == 'D':
                avgs = get_historical_avg(zc, date, 12, 16)
            else:
                avgs = get_historical_avg(zc, date, 19, 22)
            if avgs['temperature_2m'] >= 57.0:
                avgs = pd.DataFrame([avgs]).rename(columns={'temperature_2m':'temp','relativehumidity_2m':'rel_hum'})
                avgs[['zip','game_date']] = zc,date
                totals = pd.concat([totals,avgs],ignore_index=True)
                totals.to_csv('temps.csv',index=False)
                continue
            else:
                pass
        else:
            avgs['temp'] = 72
            avgs['rel_hum'] = 45
            avgs[['zip','game_date']] = game_times['zip'][i],date
            #avgs = pd.DataFrame([avgs]).rename(columns={'temperature_2m':'temp','relativehumidity_2m':'rel_hum'})
            totals = pd.concat([totals,avgs],ignore_index=True)
            totals.to_csv('temps.csv',index=False)
            continue
    else:
        pass
    if game_times['D/N'][i] == 'D':
        avgs = get_historical_avg(zc, date, 12, 16)
    else:
        avgs = get_historical_avg(zc, date, 19, 22)
    avgs = pd.DataFrame([avgs]).rename(columns={'temperature_2m':'temp','relativehumidity_2m':'rel_hum'})
    avgs[['zip','game_date']] = zc,date
    totals = pd.concat([totals,avgs],ignore_index=True)
    totals.to_csv('temps.csv',index=False)
    
totals['zip'] = totals['zip'].astype(int)
games = game_times.merge(totals,on=['zip','game_date'])
games = games.drop_duplicates(subset=['zip','game_date'])
game_times[['temp','rel_hum']] = totals[['temp','rel_hum']]
#adjusting temps for domed games
domes = ['TOR','HOU','MIL','SEA','MIA','AZ','TEX','TB']
dome_th = {
    'AZ':  {'temp': 77, 'humidity': 32.5},  # Chase Field
    'HOU': {'temp': 73, 'humidity': 55},    # Daikin Park
    'MIA': {'temp': 72, 'humidity': 55},    # loanDepot park
    'MIL': {'temp': 'min(outdoor + 20, 62)', 'humidity': 45},  # American Family Field
    'SEA': {'temp': 'outdoor', 'humidity': 45},  # T-Mobile Park
    'TB':  {'temp': 72, 'humidity': 55},     # Tropicana Field
    'TEX': {'temp': 73, 'humidity': 45},     # Globe Life Field
    'TOR': {'temp': 70, 'humidity': 45}}
game_times[['adj_temp','adj_hum']] = game_times[['temp','rel_hum']]
for i in range(len(game_times)):
    if game_times.Stadium[i] in domes:
        if game_times.roof[i] == 'closed':
            if game_times.Stadium[i] == 'MIL':
                if game_times.temp[i] + 20 >= 62:
                    game_times.adj_temp[i] = 62
                    continue
                else:
                    game_times.adj_temp[i] = game_times.temp[i] + 20
                    continue
            elif game_times.Stadium[i] == 'SEA':
                game_times.adj_hum[i] =  dome_th[game_times.Stadium[i]]['humidity']
                continue
            else:
                pass
            game_times.adj_temp[i] =  dome_th[game_times.Stadium[i]]['temp']
            game_times.adj_hum[i] =  dome_th[game_times.Stadium[i]]['humidity']
        else:
            pass
    else:
         pass   
game_times.to_csv('gametimes.csv',index=False)
#%% potentially getting dome games?  # WRITTEN BY CLAUDE
import requests
import pandas as pd

session = requests.Session()
BASE = "https://statsapi.mlb.com/api"
#games = pd.read_csv('gametimes.csv')
# MLB team ids (same as the team_id column in your HR table)
TEAM_ID = {
    'ATH':133,'ATL':144,'AZ':109,'BAL':110,'BOS':111,'CHC':112,'CIN':113,'CLE':114,
    'COL':115,'CWS':145,'DET':116,'HOU':117,'KC':118,'LAA':108,'LAD':119,'MIA':146,
    'MIL':158,'MIN':142,'NYM':121,'NYY':147,'PHI':143,'PIT':134,'SD':135,'SEA':136,
    'SF':137,'STL':138,'TB':139,'TEX':140,'TOR':141,'WSH':120,
}
RETRACTABLE = {'TOR','HOU','MIL','SEA','MIA','AZ','TEX'}   # roof status must be looked up
FIXED_DOME  = {'TB'}                                       # Tropicana Field
OUTDOOR_TB_YEARS = {2025}                                  # Rays played at Steinbrenner Field (open air)

def roof_rule(stadium, year):
    """'open' / 'closed' when the park decides it, 'check' when the roof must be looked up."""
    if stadium in FIXED_DOME:
        return 'open' if year in OUTDOOR_TB_YEARS else 'closed'
    if stadium in RETRACTABLE:
        return 'check'
    return 'open'                                          # no roof at all


def roof_from_condition(condition):
    c = (condition or '').lower()
    if not c:
        return None
    if 'roof closed' in c or c == 'dome':
        return 'closed'
    return 'open'


def condition_from_feed(game_pk):
    """Fallback: per-game feed, used only when the schedule has no weather block."""
    r = session.get(f"{BASE}/v1.1/game/{int(game_pk)}/feed/live", timeout=15)
    r.raise_for_status()
    return r.json().get("gameData", {}).get("weather", {}).get("condition")


def get_home_games(team_id, start, end):
    """{date: [(game_pk, weather_condition), ...]} for a team's home games in the range."""
    r = session.get(f"{BASE}/v1/schedule", params={
        "sportId": 1, "teamId": team_id,
        "startDate": start, "endDate": end,
        "hydrate": "weather",
    }, timeout=20)
    r.raise_for_status()
    out = {}
    for d in r.json().get("dates", []):
        for g in d["games"]:
            if g["teams"]["home"]["team"]["id"] != team_id:
                continue
            if g["status"]["detailedState"] in ("Postponed", "Cancelled"):
                continue
            out.setdefault(d["date"], []).append((g["gamePk"], g.get("weather", {}).get("condition")))
    return out


def add_game_info(games):
    """Adds 'game_pk' and 'roof' ('open' / 'closed' / 'unknown') to the games frame."""
    games = games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"]).dt.strftime("%Y-%m-%d")
    pk_map, roof_map = {}, {}

    for (stad, year), grp in games.groupby(["Stadium", "year"]):
        rule = roof_rule(stad, year)
        sched = get_home_games(TEAM_ID[stad], grp["game_date"].min(), grp["game_date"].max())

        for d in grp["game_date"].unique():
            matches = sched.get(d)
            if not matches:
                pk_map[(stad, d)] = None
                roof_map[(stad, d)] = rule if rule != "check" else "unknown"
                continue

            pk, cond = matches[0]                      # first game if there was a doubleheader
            pk_map[(stad, d)] = pk
            if rule != "check":
                roof_map[(stad, d)] = rule
                continue

            status = roof_from_condition(cond)
            if status is None:                         # schedule had no weather: ask the game feed
                try:
                    status = roof_from_condition(condition_from_feed(pk))
                except requests.RequestException:
                    status = None
            roof_map[(stad, d)] = status or "unknown"

    keys = list(zip(games["Stadium"], games["game_date"]))
    games["game_pk"] = pd.array([pk_map.get(k) for k in keys], dtype="Int64")
    games["roof"] = [roof_map.get(k, "unknown") for k in keys]
    return games

games.to_csv('gametimes.csv',index=False)
games['year'] = pd.to_datetime(games['game_date']).dt.year
games = add_game_info(games)
print(games["roof"].value_counts())
print(games.head())
games.to_csv('gametimes.csv',index=False)
#%%
import pandas as pd
from statistics import mean
domes = ['AZ','HOU','MIA','MIL','SEA','TB','TEX','TOR']
times = pd.read_csv('gametimes.csv')
times = times[~times['Stadium'].isin(domes)]
times = times[['date','temp','rel_hum','Stadium']].rename(columns={'Stadium':'home_team','date':'game_date'})
pitches = pd.read_csv('pitches_p.csv')
fbb = pitches.query('in_play==1').dropna(subset=['estimated_woba_using_speedangle'])
fbb = fbb.merge(times,on=['game_date','home_team'])
fbb = fbb.query('fly_ball == 1')
sum(fbb.home_run)/len(fbb)
# fb/hr = 15%
mean(fbb.temp)
# avg temp: 72
16.3/15
fbb[['launch_speed','launch_angle']] = round(fbb[['launch_speed','launch_angle']])
subset = fbb.groupby('launch_speed')[['estimated_woba_using_speedangle','hit_distance_sc']].mean().reset_index()
subset = subset.sort_values(by='launch_speed',ascending=False).reset_index(drop=True)
subset['change'] = round(subset['estimated_woba_using_speedangle'].pct_change()*100,1)
fbs = fbb.query('launch_speed >= 95 and launch_speed <= 100 and launch_angle >= 25 and launch_angle <= 30').dropna()
fbs[['temp','rel_hum']] = round(fbs[['temp','rel_hum']],-1)
temp = fbs.groupby('rel_hum').agg(
    distance=('hit_distance_sc','mean'),
    count=('rel_hum','size')).reset_index()
#import matplotlib.pyplot as plt
#plt.hist(fbb.launch_speed,bins=30)
#%% removing old weather and park factors
import pandas as pd
times = pd.read_csv('gametimes.csv')[['date','Stadium','temp']]
domes = ['AZ','HOU','MIA','MIL','SEA','TB','TEX','TOR']
archive = pd.read_csv('v2_ratings.csv')
archive = archive.merge(times,on=['date','Stadium']).reset_index(drop=True)
hr_by_month = {3:0.93,4:0.93,5:0.95,6:1.02,7:1.05,8:1.04,9:1.01}
factors = pd.read_excel('HR_factors.xlsx')
for i in range(len(archive)):
    month = archive.month[i]
    bats = archive.stand[i]
    throws = archive.p_throws[i]
    if bats == "S" and throws == 'R':
        bats = 'L'
    elif bats == "S" and throws == 'L':
        bats = 'R'
    stadium = archive.team[i]
    c_year = archive.year[i]
    # remove old weather rating
    archive.rating[i] = round(archive.rating[i]/hr_by_month[month],2)
    # remove old park factors
    park = factors.query('Handedness == @bats and team == @stadium and year == @c_year').reset_index(drop=True)
    archive.rating[i] = round(archive.rating[i]/float(park.HR.values),2)
#%% new weather and stadium 3.98
archive.temp = archive.temp.round()
archive = archive.drop(80228).reset_index()
for i in range(len(archive)):
    #temp
    if archive.Stadium[i] in domes and archive.temp[i] > 80:
        archive.temp[i] = 80
    temp_diff = int(72-archive.temp[i])
    weather_mod = ((15-((temp_diff/10)))/15)
    archive.rating[i] = round(archive.rating[i]*weather_mod,2)
    # park
    bats = archive.stand[i]
    throws = archive.p_throws[i]
    if bats == "S" and throws == 'R':
        bats = 'L'
    elif bats == "S" and throws == 'L':
        bats = 'R'
    park = factors.query('Handedness == @bats and team == @stadium and year == @c_year').reset_index(drop=True)
    archive.rating[i] = round(archive.rating[i]*float(park.savant_hr.values),2)
archive.to_csv('v3_ratings.csv',index=False)
#%%
""" avg hr didn't provide large enough sample, new plan
hrs = fbb.query('home_run == 1')
avgs = hrs.groupby('description')[['launch_speed','launch_angle','hit_distance_sc','temp','rel_hum']].mean()
# looking for balls hit between 104-106 and 27-29 degree launch angle

subset = fbb.query('launch_speed >= 104 and launch_speed <= 106 and launch_angle >= 27 and launch_angle <= 29')
subset[['temp','rel_hum']] = round(subset[['temp','rel_hum']],-1)
temp = subset.groupby('temp')['hit_distance_sc'].mean().reset_index()
"""