# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 10:09:47 2026

@author: Brendan
"""
"""
UDF's used throughout the process to get weather effects, test for profits,
and create ratings. Most UDF's were orignially written by me and fed to Claude
to make the code more efficient
"""
#%% testing Unders and Overs
def backtest_overs(df, diff_thresholds=None, pred_hr_thresholds=None, bet_amount=10):
    """
    Backtest different threshold combinations for sports betting picks on OVER bets.
    Bets that players will NOT hit home runs.
    
    Parameters:
    df: DataFrame with columns ['diff', 'pred_odds', 'hr', 'odds']
    diff_thresholds: list of diff thresholds to test
    pred_hr_thresholds: list of sb_no_hr thresholds to test (as percentages)
    bet_amount: amount wagered per bet (default 10)
    
    Returns:
    DataFrame with results for each threshold combination
    """
    import pandas as pd
    from itertools import product
    import numpy as np
    # Default thresholds if not provided
    if diff_thresholds is None:
        diff_thresholds = [.02,.025,.03,.035,.04,.045,.05,.055,.06,.065,.07,.075]
    
    if pred_hr_thresholds is None:
        pred_hr_thresholds = [.08, .1, .12, .14, .15, .16, .17, .18, .2]
        #pred_hr_thresholds = [.06, .08, .1, .12, .14, .15, .16, 18, .2, .25]
    
    results = []
    
    # Test each combination of thresholds
    for diff_thresh, pred_hr_thresh in product(diff_thresholds, pred_hr_thresholds):
        
        # Create a copy of the dataframe to work with
        df_copy = df.copy()
        
        # Assign picks based on thresholds (1 if meets criteria, 0 if not)
        # For under bets: we want high under prediction (low HR probability) and positive diff
        df_copy['pick_calculated'] = np.where(
            (df_copy['over_diff'] >= diff_thresh) & (df_copy['over'] >= pred_hr_thresh), 
            1, 
            0
        )
        
        # Calculate profit for each row based on picks
        df_copy['calculated_profit'] = 0.0
        
        for idx in df_copy.index:
            if df_copy.loc[idx, 'pick_calculated'] == 1:
                # Get the odds
                odds = df_copy.loc[idx, 'over']
                
                if pd.isna(odds):
                    # Skip this pick if no odds available
                    continue
                
                if df_copy.loc[idx, 'hr'] == 1:
                    # WIN: Player hit a home run
                    profit = round((10/odds) - 10,2)
                    df_copy.loc[idx, 'calculated_profit'] = profit
                else:
                    # LOSS: Player hit a home run
                    df_copy.loc[idx, 'calculated_profit'] = -bet_amount
            else:
                # No pick: no profit or loss
                df_copy.loc[idx, 'calculated_profit'] = 0.0
        
        # Filter to only the picks made
        picks_made = df_copy[df_copy['pick_calculated'] == 1].copy()
        
        if len(picks_made) == 0:
            # No qualifying picks
            results.append({
                'diff_threshold': diff_thresh,
                'pred_hr_threshold': pred_hr_thresh,
                'num_picks': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0,
                'total_profit': 0,
                'total_wagered': 0,
                'roi': 0,
                'avg_profit_per_pick': 0,
                'profit_per_day': 0
            })
            continue
        
        # Calculate metrics
        num_picks = len(picks_made)
        wins = (picks_made['hr'] == 1).sum()  # WIN when hr == 0 for under bets
        losses = num_picks - wins
        win_rate = (wins / num_picks) * 100 if num_picks > 0 else 0
        
        # Calculate profit using our calculated profits
        total_profit = picks_made['calculated_profit'].sum()
        total_wagered = num_picks * bet_amount
        roi = (total_profit / total_wagered) * 100 if total_wagered > 0 else 0
        avg_profit_per_pick = total_profit / num_picks if num_picks > 0 else 0
        
        # Calculate profit per day
        unique_dates = picks_made['date'].nunique() if 'date' in picks_made.columns else 1
        profit_per_day = total_profit / unique_dates if unique_dates > 0 else 0
        
        results.append({
            'diff_threshold': diff_thresh,
            'pred_hr_threshold': pred_hr_thresh,
            'num_picks': num_picks,
            'wins': wins,
            'losses': losses,
            'win_rate': round(win_rate, 2),
            'total_profit': round(total_profit, 2),
            'total_wagered': total_wagered,
            'roi': round(roi, 2),
            'avg_profit_per_pick': round(avg_profit_per_pick, 2),
            'profit_per_day': round(profit_per_day, 2)
        })
    
    # Convert to DataFrame and sort by ROI descending
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('total_profit', ascending=False).reset_index(drop=True)
    
    return results_df
def backtest_unders(df, diff_thresholds=None, pred_hr_thresholds=None, bet_amount=10):
    """
    Backtest different threshold combinations for sports betting picks on UNDER bets.
    Bets that players will NOT hit home runs
    
    Parameters:
    df: DataFrame with columns ['diff', 'pred_odds', 'hr', 'odds']
    diff_thresholds: list of diff thresholds to test
    pred_hr_thresholds: list of sb_no_hr thresholds to test (as percentages)
    bet_amount: amount wagered per bet (default 10)
    
    Returns:
    DataFrame with results for each threshold combination
    """
    import pandas as pd
    from itertools import product
    import numpy as np
    
    # Default thresholds if not provided
    if diff_thresholds is None:
        diff_thresholds = [.02,.025,.03,.035,.04,.045,.05,.055,.06,.065,.07,.075]
    
    if pred_hr_thresholds is None:
        pred_hr_thresholds = [.92, .90, .88, .86, .85, .84, .82, .80]
    
    results = []
    
    # Test each combination of thresholds
    for diff_thresh, pred_hr_thresh in product(diff_thresholds, pred_hr_thresholds):
        
        # Create a copy of the dataframe to work with
        df_copy = df.copy()
        
        # Assign picks based on thresholds (1 if meets criteria, 0 if not)
        # For under bets: we want high under prediction (low HR probability) and positive diff
        df_copy['pick_calculated'] = np.where(
            (df_copy['under_diff'] >= diff_thresh) & (df_copy['under'] >= pred_hr_thresh), 
            1, 
            0
        )
        
        # Calculate profit for each row based on picks
        df_copy['calculated_profit'] = 0.0
        
        for idx in df_copy.index:
            if df_copy.loc[idx, 'pick_calculated'] == 1:
                # Get the odds
                odds = df_copy.loc[idx, 'under']
                
                if pd.isna(odds):
                    # Skip this pick if no odds available
                    continue
                
                if df_copy.loc[idx, 'hr'] == 0:
                    # WIN: Player did NOT hit a home run
                    profit = round((10/odds) - 10,2)
                    df_copy.loc[idx, 'calculated_profit'] = profit
                else:
                    # LOSS: Player hit a home run
                    df_copy.loc[idx, 'calculated_profit'] = -bet_amount
            else:
                # No pick: no profit or loss
                df_copy.loc[idx, 'calculated_profit'] = 0.0
        
        # Filter to only the picks made
        picks_made = df_copy[df_copy['pick_calculated'] == 1].copy()
        
        if len(picks_made) == 0:
            # No qualifying picks
            results.append({
                'diff_threshold': diff_thresh,
                'pred_hr_threshold': pred_hr_thresh,
                'num_picks': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0,
                'total_profit': 0,
                'total_wagered': 0,
                'roi': 0,
                'avg_profit_per_pick': 0,
                'profit_per_day': 0
            })
            continue
        
        # Calculate metrics
        num_picks = len(picks_made)
        wins = (picks_made['hr'] == 0).sum()  # WIN when hr == 0 for under bets
        losses = num_picks - wins
        win_rate = (wins / num_picks) * 100 if num_picks > 0 else 0
        
        # Calculate profit using our calculated profits
        total_profit = picks_made['calculated_profit'].sum()
        total_wagered = num_picks * bet_amount
        roi = (total_profit / total_wagered) * 100 if total_wagered > 0 else 0
        avg_profit_per_pick = total_profit / num_picks if num_picks > 0 else 0
        
        # Calculate profit per day
        unique_dates = picks_made['date'].nunique() if 'date' in picks_made.columns else 1
        profit_per_day = total_profit / unique_dates if unique_dates > 0 else 0
        
        results.append({
            'diff_threshold': diff_thresh,
            'pred_hr_threshold': pred_hr_thresh,
            'num_picks': num_picks,
            'wins': wins,
            'losses': losses,
            'win_rate': round(win_rate, 2),
            'total_profit': round(total_profit, 2),
            'total_wagered': total_wagered,
            'roi': round(roi, 2),
            'avg_profit_per_pick': round(avg_profit_per_pick, 2),
            'profit_per_day': round(profit_per_day, 2)
        })
    
    # Convert to DataFrame and sort by ROI descending
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('total_profit', ascending=False).reset_index(drop=True)
    
    return results_df
#%% Weather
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
def roof_rule(stadium, year):
    #games = pd.read_csv('gametimes.csv')
    # MLB team ids (same as the team_id column in your HR table)
    RETRACTABLE = {'TOR','HOU','MIL','SEA','MIA','AZ','TEX'}   # roof status must be looked up
    FIXED_DOME  = {'TB'}                                       # Tropicana Field
    OUTDOOR_TB_YEARS = {2025} 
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
    import requests
    session = requests.Session()
    BASE = "https://statsapi.mlb.com/api"
    """Fallback: per-game feed, used only when the schedule has no weather block."""
    r = session.get(f"{BASE}/v1.1/game/{int(game_pk)}/feed/live", timeout=15)
    r.raise_for_status()
    return r.json().get("gameData", {}).get("weather", {}).get("condition")


def get_home_games(team_id, start, end):
    import requests
    session = requests.Session()
    BASE = "https://statsapi.mlb.com/api"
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
    import pandas as pd
    import requests
    TEAM_ID = {
        'ATH':133,'ATL':144,'AZ':109,'BAL':110,'BOS':111,'CHC':112,'CIN':113,'CLE':114,
        'COL':115,'CWS':145,'DET':116,'HOU':117,'KC':118,'LAA':108,'LAD':119,'MIA':146,
        'MIL':158,'MIN':142,'NYM':121,'NYY':147,'PHI':143,'PIT':134,'SD':135,'SEA':136,
        'SF':137,'STL':138,'TB':139,'TEX':140,'TOR':141,'WSH':120}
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
#%% create ratings
def modify_batters(bat_sub,date):
    import pandas as pd
    from statistics import mean
    import numpy as np
    year = int(date[:4])
    rates_g = pd.read_csv('comp_data_b.csv')
    rates_f = pd.read_csv('batter_pitch_data.csv')
    #train = pd.read_csv('batters_trainset_presplitdata_11_20.csv')
    bat_sub = bat_sub.query('game_year == @year and game_date <= @date')
    #bavgs = pd.read_csv('league_avg_rates_1526_0912.csv').drop(columns=['bip','swing','pitch_count'])
    bbb = bat_sub.query('in_play ==1')
    bbb = bbb.dropna(subset=['estimated_woba_using_speedangle'])
    bbb['pull_air'] = bbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
    """
    if int(date[5:7]) < 6:
        min_bbe = 5
    else:
        min_bbe = 10
    """
    grouped = bat_sub.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
    whiff =('whiff','sum'),
    chase=('chase','sum'),
    swing =('swing','sum'),
    zswing =('zswing','sum'),
    zone = ('in_zone','sum'),
    zcon =('z_con','sum'),
    ocon = ('o_con','sum'),
    home_run =('home_run','sum'),
    bip=('in_play','sum'),
    pitch_count=('pitch_type', 'size'),
    age=('age_bat','mean')
    ).query('bip >= 1').reset_index()
    xgrouped = bbb.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
    tot_wob =('estimated_woba_using_speedangle','sum'),
    max_ev=('launch_speed','max'),
    pull_air=('pull_air','sum'),
    ev=('launch_speed','mean'),
    la=('p_zone','mean'),
    hh=('hh', 'sum'),
    barrels =('barrel','sum'),
    poorly_hit=('weak','sum'),
    fly_ball =('fly_ball','sum'),
    ground_ball =('ground_ball','sum'),
    line_drive =('line_drive','sum'),
    count=('in_play','sum')).reset_index()
    xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
    xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['count'],3)
    xgrouped = xgrouped.drop(columns=['tot_wob','count'])
    #xgrouped = xgrouped[['player_name','playerid','game_year','pull_air','xwobacon','max_ev','ev','la']]
    grouped = grouped.merge(xgrouped,on=['player_name','playerid', 'game_year','pitch_type'])

    grouped = grouped.drop(grouped.query('fly_ball == 0 or chase == 0 or zone == 0 or zswing == 0').index).reset_index(drop=True)
    grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
    pas = bat_sub[['events','playerid','game_year','pitch_type']].dropna().groupby(['playerid','game_year','pitch_type']).size().reset_index().rename(columns={0:'pa'})
    grouped = grouped.merge(pas,on=['playerid','game_year','pitch_type'])
    b_rates = grouped[['player_name','playerid','game_year','pitch_type','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                     'pitch_count','bip','swing']]
    b_rates[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
    b_rates['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
    b_rates['hh'] = round(grouped['hh']/grouped['bip'],3)*100
    b_rates['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
    b_rates['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
    b_rates['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
    b_rates['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
    b_rates['zswing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
    b_rates['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
    b_rates['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
    b_rates['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
    b_rates['age'] = grouped.age
    b_rates['bbe'] = b_rates.bip
    b_rates = b_rates.drop(columns=['bip','swing','pitch_count'])
    
    """
    # getting feature values for comp weighting
    import xgboost as xgb
    X = train.iloc[:,3:18]
    y = train.post_hr
    b_model = xgb.XGBRegressor(
        n_estimators=2000, # most trees possible
        learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
        max_depth=4, # max number of splits for each tree
        subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
        colsample_bytree=0.8, # similar to subsample, but now features instead of observations
        random_state=42,
        #early_stopping_rounds=50, # stops after this many trees if learning not improving
        eval_metric="rmse")
    b_model = b_model.fit(X, y)
    feature_weights = pd.Series(b_model.feature_importances_, index=X.columns)
    """
    # CREATING AVERAGE FOR THIS YEAR UP UNTIL THIS DATE
    avg_g = bat_sub.groupby('game_year').agg(
    whiff =('whiff','sum'),
    chase=('chase','sum'),
    swing =('swing','sum'),
    zswing =('zswing','sum'),
    zone = ('in_zone','sum'),
    zcon =('z_con','sum'),
    ocon = ('o_con','sum'),
    home_run =('home_run','sum'),
    bip=('in_play','sum'),
    pitch_count=('pitch_type', 'size')
    ).reset_index()
    avg_bb = bbb.groupby(['game_year']).agg(
    tot_wob =('estimated_woba_using_speedangle','sum'),
    max_ev=('launch_speed','max'),
    pull_air=('pull_air','sum'),
    ev=('launch_speed','mean'),
    la=('p_zone','mean'),
    hh=('hh', 'sum'),
    barrels =('barrel','sum'),
    poorly_hit=('weak','sum'),
    fly_ball =('fly_ball','sum'),
    ground_ball =('ground_ball','sum'),
    line_drive =('line_drive','sum'),
    count=('in_play','sum')).reset_index()
    avg_bb['xwobacon'] = round(avg_bb['tot_wob']/avg_bb['count'],3)
    avg_bb['pull_air'] = round(avg_bb['pull_air']/avg_bb['count'],3)
    avg_bb = avg_bb.drop(columns=['tot_wob','count'])
    #xgrouped = xgrouped[['player_name','playerid','game_year','pull_air','xwobacon','max_ev','ev','la']]
    avg_g = avg_g.merge(avg_bb,on='game_year')
    avg_g['gb/fb'] = (avg_g['ground_ball']/avg_g['fly_ball'])
    bavgs = avg_g[['game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                     'pitch_count','bip','swing']]
    bavgs[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
    bavgs['whiff'] = round(avg_g['whiff']/avg_g['swing'],3)*100
    bavgs['hh'] = round(avg_g['hh']/avg_g['bip'],3)*100
    bavgs['ld'] = round((avg_g['line_drive'])/avg_g['bip'],3)*100
    bavgs['hr'] = round(sum(grouped.home_run)/sum(grouped.pa),3)*100
    bavgs['barrel'] = round((avg_g['barrels'])/avg_g['bip'],3)*100
    bavgs['weak'] = round((avg_g['poorly_hit'])/avg_g['bip'],3)*100
    bavgs['zswing%'] = round((avg_g['zswing'])/(avg_g['zone']),3)*100
    bavgs['chase%'] = round((avg_g['chase'])/(avg_g['pitch_count']-avg_g['zone']),3)*100
    bavgs['zcon%'] = round((avg_g['zcon'])/(avg_g['zswing']),3)*100
    bavgs['ocon%'] = round((avg_g['ocon'])/avg_g['chase'],3)*100
    bavgs = bavgs.drop(columns=['bip','swing','pitch_count'])
    for i in range(len(b_rates)):
        b_rates.iloc[i,4:20] = (b_rates.iloc[i,4:20]/bavgs.iloc[:,1:]).astype(float).round(2)
    b_rates = b_rates.dropna()
    
    
    #trying something new
    
    CURRENT_YEAR = 2026
    comp_columns = ['max_ev','whiff','hh','zswing%','chase%','zcon%','ocon%']
    mean_bbe = round(mean(rates_g.bbe))
    DROP = ['player_name', 'playerid', 'game_year']

    # Stat columns by NAME (from rates_g, as before), then confirm rates_f has them too
    STAT_COLS = rates_g.columns[3:19].tolist()
    print(STAT_COLS)
    missing = [c for c in STAT_COLS if c not in rates_f.columns]
    assert not missing, f"rates_f is missing stat columns: {missing}"
    
    # ---- one-time lookups ----
    f_pp     = dict(tuple(rates_f.groupby(['playerid', 'pitch_type'], sort=False)))   # pitch-specific history
    g_player = dict(tuple(rates_g.groupby('playerid', sort=False)))                   # aggregate, for avgs
    b_player = dict(tuple(b_rates.groupby('playerid', sort=False)))
    chk_by   = dict(tuple(rates_g[rates_g.game_year != CURRENT_YEAR].groupby('age', sort=False)))   # aggregate comps
    cmp_by   = dict(tuple(rates_g.groupby('age', sort=False)))
    f_empty  = rates_f.iloc[0:0]


    def add_placeholder(subset, game_year, age):
        new = len(subset)
        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
        subset.loc[new, 'game_year'] = game_year
        subset.loc[new, 'age'] = age
        subset.loc[new, 'bbe'] = mean_bbe
        subset.loc[new, STAT_COLS] = 1
        subset.loc[new, 'max_ev'] = 0.9
        return subset.sort_values(by='game_year', ascending=True).reset_index(drop=True)


    def comp_estimate(check_age, comp_age, ref_row):
        """Comps come from AGGREGATE rates_g rows (no pitch type)."""
        check = chk_by.get(check_age)
        comp = cmp_by.get(comp_age)
        if check is None or comp is None or len(check) < 3:
            return None
    
        actual_vec = ref_row[comp_columns].to_numpy(float)
        d = np.abs(comp[comp_columns].to_numpy(float) - actual_vec).sum(axis=1)
        pid_diff = pd.Series(d, index=comp['playerid'].values).groupby(level=0).sum()
    
        diffs = check['playerid'].map(pid_diff)
        ok = diffs.notna()
        if ok.sum() < 3:
            return None
        cl = (pd.DataFrame({'playerid': check['playerid'][ok].values, 'diff': diffs[ok].values})
                .drop_duplicates().sort_values(by='diff', ascending=True).head(5))
        check = check[check['playerid'].isin(cl['playerid'])]
    
        cols = check.columns[check.columns.get_loc('xwobacon'):check.columns.get_loc('hr') + 1]
        vals = np.average(check[cols].to_numpy(float), axis=0, weights=check['bbe'].to_numpy(float))
        result = pd.DataFrame([np.round(vals * 0.75 + 0.25, 2)], columns=cols)
        result['bbe'] = round(check['bbe'].sum() / len(check))
        return result
    
    
    def attach_comp(subset, result, name, game_year, age, pitch):
        # pitch_type is set again, since the subset now carries it
        result[['playerid', 'player_name', 'game_year', 'age', 'pitch_type']] = \
            name, subset.player_name[0], game_year, age, pitch
        return (pd.concat([subset, result], ignore_index=True)
                  .sort_values(by='game_year', ascending=True).reset_index(drop=True))
    
    
    years   = b_rates.game_year.to_numpy()
    names   = b_rates.playerid.to_numpy()
    pitches = b_rates.pitch_type.to_numpy()
    
    rows = []
    for i in range(len(b_rates)):
        actual = b_rates.iloc[[i]].reset_index(drop=True)
        year, name, pitch = years[i], names[i], pitches[i]
        p_year = year - 2
    
        # ---- pitch-specific history from rates_f (n-2 and n-1 only) + the current season ----
        f = f_pp.get((name, pitch), f_empty)
        prior = f[(f.game_year >= p_year) & (f.game_year < year)]
        subset = (pd.concat([prior.reset_index(drop=True),
                             actual.reindex(columns=rates_f.columns)], ignore_index=True)
                    .sort_values('game_year').reset_index(drop=True))
    
        # ---- overall (bbe-weighted, regressed) average, from rates_g as before ----
        g = g_player.get(name)
        hist = g[(g.game_year >= p_year) & (g.game_year < year)] if g is not None else rates_g.iloc[0:0]
        all_stats = pd.concat([hist.reset_index(drop=True), b_player[name].reset_index(drop=True)],
                              ignore_index=True)
        w = all_stats['bbe'].to_numpy(float)
        tot = w.sum()
        avgs = np.average(all_stats[STAT_COLS].to_numpy(float), axis=0, weights=w)
        avgs = avgs * 0.90 + 0.1 if tot >= 180 else avgs * (tot / 200) + (1 - tot / 200)
        avgs = dict(zip(STAT_COLS, np.round(avgs, 2)))
        avgs['bbe'] = round(tot / len(all_stats))
        avgs['age'] = mean(subset.age)
    
        # ---- comps only if the pitch-specific data isn't complete (current season + prior two) ----
        if len(subset) < 3:
            age = int(actual.age.iloc[0])
            n2comp = 0
    
            if len(subset) == 1 or (len(subset) == 2 and subset.game_year.min() == p_year):
                est = comp_estimate(age - 1, age, actual)
                subset = (add_placeholder(subset, year - 1, age - 1) if est is None
                          else attach_comp(subset, est, name, year - 1, age - 1, pitch))
                n2comp = 1
    
            if len(subset) != 3:
                if n2comp:
                    subset = add_placeholder(subset, year - 2, age - 2)
                else:
                    est = comp_estimate(age - 2, age - 1, subset.loc[[0]])
                    subset = (add_placeholder(subset, year - 2, age - 2) if est is None
                              else attach_comp(subset, est, name, year - 2, age - 2, pitch))
    
        # ---- build the single output row ----
        row = actual.iloc[0].to_dict()
        row.update({f'{k}_n2': v for k, v in subset.iloc[0].drop(DROP).items()})
        row.update({f'{k}_n1': v for k, v in subset.iloc[1].drop(DROP).items()})
        row.update({f'{k}_avg': v for k, v in avgs.items()})
        rows.append(row)

    test = pd.DataFrame(rows)
    test = test.drop(columns=['pitch_type_n1','pitch_type_n2'])
    test = test.iloc[:,:76]
    test = test.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model("b_model.json")
    #test = test.rename(columns={'zswing%':'swing%','zswing%_n2':'swing%_n2','zswing%_n1':'swing%_n1','zswing%_avg':'swing%_avg'})
    X = test.drop(columns=['game_year','player_name','playerid','pitch_type'])
    expected_order = model.get_booster().feature_names
    X = X[expected_order]
    test['pred_hr'] = model.predict(X).round(2)
    test = test[['player_name','playerid','pitch_type','pred_hr']]
    test['pred_hr'] = test['pred_hr'].clip(lower=0.01)
    return test
    """
    comp_columns = ['max_ev','whiff','hh','zswing%','chase%','zcon%','ocon%']
    test = pd.DataFrame()
    for i in range(len(b_rates)):
        n2comp = 0
        actual = pd.DataFrame(b_rates.loc[i]).T.reset_index(drop=True)
        year = b_rates.game_year[i]
        n1_cyear = year - 1
        p_year = b_rates.game_year[i] - 2
        name = b_rates.playerid[i]
        pitch = b_rates.pitch_type[i]
        subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year and pitch_type == @pitch').reset_index(drop=True)
        if subset.empty: continue 
        else: pass
        if len(subset) > 3:
            subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year and pitch_type == @pitch').reset_index(drop=True)
        subset.iloc[-1:] = actual
        # getting the players overall average for their actual data

        #if len(subset)==1: avgs = subset
        #else: avgs = subset.drop(columns=['game_year']).groupby(['player_name','playerid']).mean().round(2).reset_index()

        all_stats = rates_g.query('playerid == @name and game_year >= @p_year and game_year < @year').reset_index(drop=True)
        so_far = b_rates.query('playerid == @name').reset_index(drop=True)
        all_stats = pd.concat([all_stats,so_far],ignore_index=True)
        avg_cols = all_stats.columns[4:20].tolist()
        weights = all_stats['bbe']
        avgs = pd.DataFrame({col: [average(all_stats[col], weights=weights)] for col in avg_cols})
        if sum(all_stats.bbe) >= 180:
            avgs = avgs*0.90 + 0.1
        else:
            avgs = avgs*(sum(all_stats.bbe)/200) + (1-(sum(all_stats.bbe)/200))
        avgs = avgs.round(2)
        avgs['bbe'] = round(sum(all_stats.bbe)/len(all_stats))
        avgs['age'] = mean(subset.age)
        if len(subset) < 3:
            if len(subset) == 1 or (len(subset) == 2 and min(subset.game_year) == p_year) :
                age_n1 = int(actual.age.values) - 1
                age = int(actual.age.values)
                check = rates_g.query('age == @age_n1 and game_year != 2026 and pitch_type == @pitch').reset_index(drop=True)
                if check.empty or len(check) < 3:
                    subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                    subset.game_year[1] = subset.game_year[1]-1
                    subset.age[1] = subset.age[1]-1
                    subset.bbe[1] = round(mean(rates_g.bbe))
                    subset.iloc[1:,4:20] = 1
                    subset.max_ev[1] = 0.9
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                    n2comp = 1
                else:
                    comp_list = pd.DataFrame()
                    for q in range(len(check)):
                        pid = check.playerid[q]
                        comp = rates_g.query('playerid == @pid and age == @age and pitch_type == @pitch')
                        if comp.empty:
                            continue
                        diff = abs((comp[comp_columns].values - actual[comp_columns].values).astype(float))
                        diff = pd.Series(float(sum(diff.flatten())),name='diff')
                        #diff = abs((comp.iloc[:,3:18].values - actual.iloc[:,3:18].values).astype(float))
                        #diff = diff * feature_weights.values
                        #diff = pd.Series(float(sum(diff.flatten())),name='diff') 
                        pid = pd.Series(pid,name='playerid')
                        data = pd.concat([pid,diff],axis=1)
                        comp_list = pd.concat([comp_list,data],ignore_index=True)
                    if comp_list.empty or len(comp_list) < 3:
                        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                        subset.game_year[1] = subset.game_year[1]-1
                        subset.age[1] = subset.age[1]-1
                        subset.bbe[1] = round(mean(rates_g.bbe))
                        subset.iloc[1:,4:20] = 1
                        subset.max_ev[1] = 0.9
                        subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        n2comp = 1
                    else:
                        comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(5)
                        check = check[check['playerid'].isin(comp_list.playerid)]
                        start = check.columns.get_loc('xwobacon')
                        end = check.columns.get_loc('hr')
                        avg_cols = check.columns[start:end+1].tolist()
                        weights = check['bbe']
                        result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                        result = result*0.75 + 0.25
                        result = result.round(2)
                        result['bbe'] = round(sum(check.bbe)/len(check))
                        result[['playerid','player_name','game_year','age','pitch_type']] = name,subset.player_name[0],(n1_cyear),age_n1,pitch
                        subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        n2comp=1
            else:
                pass
            if len(subset) == 3:
                pass
            else:
                if n2comp == 1:
                    subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                    subset.game_year[2] = subset.game_year[2]-1
                    subset.age[2] = subset.age[2]-1
                    subset.bbe[2] = round(mean(rates_g.bbe))
                    subset.iloc[2:,4:20] = 1
                    subset.max_ev[2] = 0.9
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                else:
                    age_n1 -= 1
                    age -= 1
                    n1act = pd.DataFrame(subset.loc[0]).T
                    check = rates_g.query('age == @age_n1 and game_year != 2026 and pitch_type == @pitch').reset_index(drop=True)
                    if check.empty or len(check) < 3:
                        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                        subset.game_year[2] = subset.game_year[2]-1
                        subset.age[2] = subset.age[2]-1
                        subset.bbe[2] = round(mean(rates_g.bbe))
                        subset.iloc[2:,4:20] = 1
                        subset.max_ev[2] = 0.9
                        subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                    else:
                        comp_list = pd.DataFrame()
                        for q in range(len(check)):
                            pid = check.playerid[q]
                            comp = rates_g.query('playerid == @pid and age == @age and pitch_type == @pitch')
                            if comp.empty:
                                continue
                            diff = abs((comp[comp_columns].values - n1act[comp_columns].values).astype(float))
                            diff = pd.Series(float(sum(diff.flatten())),name='diff')
                            #diff = abs((comp.iloc[:,3:18].values - n1act.iloc[:,3:18].values).astype(float))
                            #diff = diff * feature_weights.values
                            #diff = pd.Series(float(sum(diff.flatten())),name='diff') 
                            pid = pd.Series(pid,name='playerid')
                            data = pd.concat([pid,diff],axis=1)
                            comp_list = pd.concat([comp_list,data],ignore_index=True)
                        if comp_list.empty or len(comp_list) < 3:
                            subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                            subset.game_year[2] = subset.game_year[2]-1
                            subset.age[2] = subset.age[2]-1
                            subset.bbe[2] = round(mean(rates_g.bbe))
                            subset.iloc[2:,4:20] = 1
                            subset.max_ev[2] = 0.9
                            subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        else:
                            comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(5)
                            check = check[check['playerid'].isin(comp_list.playerid)]
                            start = check.columns.get_loc('xwobacon')
                            end = check.columns.get_loc('hr')
                            avg_cols = check.columns[start:end+1].tolist()
                            weights = check['bbe']
                            result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                            
                            result = result*(0.75) + 0.25
                            result = result.round(2)
                            result['bbe'] = round(sum(check.bbe)/len(check))
                            result[['playerid','player_name','game_year','age','pitch_type']] = name,subset.player_name[0],(year-2),age_n1,pitch
                            subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
        else:
            pass
        rates_n2 = pd.DataFrame(subset.loc[0]).T
        rates_n2 = rates_n2.drop(columns=['player_name','playerid','game_year'])
        rates_n2 = rates_n2.add_suffix('_n2').reset_index(drop=True)
        actual[rates_n2.columns] = rates_n2
        
        rates_n1 = pd.DataFrame(subset.loc[1]).T
        rates_n1 = rates_n1.drop(columns=['player_name','playerid','game_year'])
        rates_n1 = rates_n1.add_suffix('_n1').reset_index(drop=True)
        actual[rates_n1.columns] = rates_n1
        #actual = actual.drop(columns=['bat_speed','bat_speed_n2','bat_speed_n1'])
        avgs = avgs.add_suffix('_avg').reset_index(drop=True)
        actual[avgs.columns] = avgs
        test = pd.concat([test,actual],ignore_index=True)
    #test = test.drop(columns=['pitch_type_n2','pitch_type_n1'])
    test = test.iloc[:,:78]
    test = test.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model("b_model.json")
    test = test.rename(columns={'zswing%':'swing%','zswing%_n2':'swing%_n2','zswing%_n1':'swing%_n1','zswing%_avg':'swing%_avg'})
    X = test.drop(columns=['game_year','player_name','playerid','pitch_type'])
    expected_order = model.get_booster().feature_names
    X = X[expected_order]
    test['pred_hr'] = model.predict(X).round(2)
    test = test[['player_name','playerid','pitch_type','pred_hr']]
    test['pred_hr'] = test['pred_hr'].clip(lower=0.01)
    return test
"""
def modify_pitchers(pit_sub,date):
    import pandas as pd
    from statistics import mean
    import numpy as np
    year = int(date[:4])
    rates_g = pd.read_csv('comp_data_p.csv')
    pit_sub = pit_sub.query('game_year == @year and game_date < @date')
    """
    if int(date[5:7]) < 6:
        min_bbe = 5
    else:
        min_bbe = 10
    """
    outings = pit_sub.groupby(['pitcher','pitcherid','batter','game_date','inning','outs_when_up','events']).agg(
        pitches=('batter','size'))
    outings = outings.reset_index()
    outings['outs'] = ((outings['inning']*3)-3) + outings['outs_when_up']
    outings = outings.groupby(['pitcher','pitcherid','game_date']).agg(
        bf=('game_date', 'size'),
        last_out=('outs','max'),
        first_out=('outs','min'))
    outings = outings.reset_index()
    outings['outs'] = outings.last_out - outings.first_out
    outings = outings.drop(columns=['first_out','last_out'])
    pitch_counts = pit_sub.groupby(['pitcherid', 'game_date']).agg(pitch_count=('pitch_type','size'))
    outings = outings.merge(pitch_counts, on=['pitcherid', 'game_date'], how='left')
    last_events = pit_sub.groupby(['pitcherid', 'game_date'])['events'].last().reset_index(name='last_event')
    outings = outings.merge(last_events, on=['pitcherid', 'game_date'], how='left')
    
    outings['outs'] += outings['last_event'].str.contains('triple_play', na=False).astype(int) * 3
    outings['outs'] += outings['last_event'].str.contains('double_play', na=False).astype(int) * 2
    outings['outs'] += (outings['last_event'].str.contains('out', na=False) | outings['last_event'].str.contains('sac', na=False)).astype(int) * 1
    outings = outings.drop(columns=['last_event'])
    outings = (outings.sort_values(by='game_date', ascending=False).groupby(['pitcherid', 'pitcher']).head(10))
    
    outings = outings.groupby(['pitcher','pitcherid']).agg(
        avg_bf=('bf','mean'),
        std_bf=('bf','std'),
        avg_outs=('outs','mean'),
        std_outs=('outs','std'),
        avg_pc=('pitch_count','mean'),
        std_pc=('pitch_count','std'),
        apps=('pitcherid','size')).reset_index()
    outings = outings.round(1)
    last_outing = pit_sub.groupby(['pitcher','pitcherid','game_date']).size().reset_index().rename(columns={0:'recent_pc'})
    last_outing = last_outing.sort_values(by='game_date',ascending=False).drop_duplicates(subset='pitcherid',keep='first')
    last_outing = last_outing[['recent_pc','pitcherid','game_date']]
    outings = outings.merge(last_outing,on='pitcherid',how='left')
    dtdate = ref = pd.Timestamp(date)
    outings['days_ago'] = (dtdate - pd.to_datetime(outings['game_date'])).dt.days
    outings = outings[['pitcherid','pitcher','avg_bf','std_bf','avg_pc','recent_pc','days_ago']]
    pavgs = pd.read_csv('league_avg_p.csv')
    pbb = pit_sub.query('in_play ==1')
    pbb = pbb.dropna(subset=['estimated_woba_using_speedangle'])
    pbb['pull_air'] = pbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
        
    grouped = pit_sub.groupby(['pitcher','pitcherid', 'game_year', 'pitch_type','p_throws']).agg(
    velo=('release_speed', 'mean'),
    spin_rate=('release_spin_rate', 'mean'),
    hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
    bip=('in_play','sum'),
    barrels =('barrel','sum'),
    poorly_hit=('weak','sum'),
    fly_ball =('fly_ball','sum'),
    ground_ball =('ground_ball','sum'),
    line_drive =('line_drive','sum'),
    whiff =('whiff','sum'),
    chase=('chase','sum'),
    swing =('swing','sum'),
    zswing =('zswing','sum'),
    zone = ('in_zone','sum'),
    zcon =('z_con','sum'),
    ocon = ('o_con','sum'),
    x_move =('pfx_x','mean'),
    z_move =('pfx_z','mean'),
    extension =('release_extension','mean'),
    home_run =('home_run','sum'),
    pitch_count=('pitch_type','size'),
    age=('age_pit','mean')).query('bip>=1').reset_index()


    xgrouped = pbb.groupby(['pitcher','pitcherid', 'game_year', 'pitch_type']).agg(
    tot_wob =('estimated_woba_using_speedangle','sum'),
    #bat_speed=('bat_speed','mean'), #only factored on bip to ensure mostly competitve swings
    pull_air=('pull_air','sum'),
    ev=('launch_speed','mean'),
    la=('p_zone','mean'),
    count=('pitch_type','size'),
    new_count=('in_play','sum')).reset_index()
    xgrouped = xgrouped.fillna(0)
    xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
    xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['new_count'],3)
    xgrouped = xgrouped[['pitcher','pitcherid','game_year','pitch_type','pull_air','xwobacon','ev','la']]
    grouped = grouped.merge(xgrouped,on=['pitcher','pitcherid','game_year','pitch_type'])
    grouped = grouped.round({'spin_rate': 0, 'velo': 1, 'x_move': 2, 'z_move': 2})
    grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
    grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
    pas = pit_sub[['events','pitcherid','game_year','pitch_type']].dropna().groupby(['pitcherid','game_year','pitch_type']).size().reset_index().rename(columns={0:'pa'})
    f_group = grouped.merge(pas,on=['pitcherid','game_year','pitch_type'])
    rates = f_group[['pitcher','pitcherid','game_year','pitch_type','p_throws','xwobacon',
                 'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
    rates[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
    rates['whiff'] = round(f_group['whiff']/f_group['swing'],3)*100
    rates['hh'] = round(f_group['hh']/f_group['bip'],3)*100
    rates['ld'] = round((f_group['line_drive'])/f_group['bip'],3)*100
    rates['hr'] = round((f_group['home_run'])/f_group['pa'],3)*100
    rates['barrel'] = round((f_group['barrels'])/f_group['bip'],3)*100
    rates['weak'] = round((f_group['poorly_hit'])/f_group['bip'],3)*100
    rates['swing%'] = round((f_group['zswing'])/(f_group['zone']),3)*100
    rates['chase%'] = round((f_group['chase'])/(f_group['pitch_count']-f_group['zone']),3)*100
    rates['zcon%'] = round((f_group['zcon'])/(f_group['zswing']),3)*100
    rates['ocon%'] = round((f_group['ocon'])/f_group['chase'],3)*100
    rates['age'] = f_group.age
    rates['bbe'] = rates.bip
    rates['pc'] = rates.pitch_count
    rates = rates.drop(columns=['bip','swing','pitch_count'])
    for i in range(len(rates)):
        data_comp = 0
        year = rates.game_year[i]
        pitch = rates.pitch_type[i]
        throws = rates.p_throws[i]
        subset = pavgs.query('game_year == @year and pitch_type == @pitch and p_throws == @throws').reset_index(drop=True)
        rates.iloc[i,5:24] = (rates.iloc[i,5:24]/subset.iloc[:,3:]).astype(float).round(2)
    

    CURRENT_YEAR = 2026                    # item 7: was hardcoded in two places
    MIN_COMPS = 3                          # item 8: matches the batter code
    comp_columns = ['velo','spin_rate','extension','x_move','z_move','whiff','swing%','chase%']
    DROP = ['pitcher', 'pitcherid', 'game_year']
    STAT = slice(5, 24)
    mean_bbe = round(mean(rates_g.bbe))
    
    g_pp     = dict(tuple(rates_g.groupby(['pitcherid','pitch_type'], sort=False)))
    g_player = dict(tuple(rates_g.groupby('pitcherid', sort=False)))
    r_player = dict(tuple(rates.groupby('pitcherid', sort=False)))
    chk_by   = dict(tuple(rates_g[rates_g.game_year != CURRENT_YEAR].groupby(['pitch_type','age'], sort=False)))
    cmp_by   = dict(tuple(rates_g.groupby(['pitch_type','age'], sort=False)))
    
    
    def add_placeholder(subset, game_year, age):
        """Item 1: edits the row just appended, with explicit year/age."""
        new = len(subset)
        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
        subset.loc[new, 'game_year'] = game_year
        subset.loc[new, 'age'] = age
        subset.loc[new, 'bbe'] = mean_bbe
        subset.iloc[new, STAT] = 1
        return subset.sort_values(by='game_year', ascending=True).reset_index(drop=True)
    
    
    def comp_estimate(pitch, check_age, comp_age, ref_row):
        check = chk_by.get((pitch, check_age))
        comp = cmp_by.get((pitch, comp_age))
        if check is None or comp is None or len(check) < MIN_COMPS:
            return None
    
        ref = ref_row[comp_columns].to_numpy(float)
        d = np.abs(comp[comp_columns].to_numpy(float) - ref).sum(axis=1)
        pid_diff = pd.Series(d, index=comp['pitcherid'].values).groupby(level=0).sum()
    
        diffs = check['pitcherid'].map(pid_diff)
        ok = diffs.notna()
        if ok.sum() < MIN_COMPS:
            return None
        cl = (pd.DataFrame({'pitcherid': check['pitcherid'][ok].values, 'diff': diffs[ok].values})
                .drop_duplicates().sort_values(by='diff', ascending=True).head(5))
        check = check[check['pitcherid'].isin(cl['pitcherid'])]
    
        cols = check.columns[check.columns.get_loc('xwobacon'):check.columns.get_loc('hr') + 1]
        vals = np.average(check[cols].to_numpy(float), axis=0, weights=check['bbe'].to_numpy(float))
        result = pd.DataFrame([np.round(vals * 0.75 + 0.25, 2)], columns=cols)
        result['bbe'] = round(check['bbe'].sum() / len(check))      # item 5: always len(check)
        return result
    
    
    def attach_comp(subset, result, name, game_year, age):
        result[['pitcherid', 'pitcher', 'game_year', 'age']] = name, subset.pitcher[0], game_year, age
        return (pd.concat([subset, result], ignore_index=True)
                  .sort_values(by='game_year', ascending=True).reset_index(drop=True))
    
    
    def overall_avgs(name, year, p_year, subset):
        """Items 4 and 8: one schema for every case; bbe-weighted and regressed toward 1 (as in batters)."""
        hist = g_player.get(name)
        hist = hist[(hist.game_year >= p_year) & (hist.game_year < year)] if hist is not None else rates_g.iloc[0:0]
        all_stats = pd.concat([hist, r_player[name]], ignore_index=True)
        avg_cols = [c for c in all_stats.columns[STAT] if c != 'bbe']
        w = all_stats['bbe'].to_numpy(float)
        tot = w.sum()
        vals = np.average(all_stats[avg_cols].to_numpy(float), axis=0, weights=w if tot > 0 else None)
        vals = vals * 0.90 + 0.1 if tot >= 180 else vals * (tot / 200) + (1 - tot / 200)
        avgs = dict(zip(avg_cols, np.round(vals, 2)))
        avgs['bbe'] = round(tot / len(all_stats))
        avgs['age'] = subset.age.mean()
        return avgs
    
    
    years   = rates.game_year.to_numpy()
    names   = rates.pitcherid.to_numpy()
    pitches = rates.pitch_type.to_numpy()
    
    rows = []
    for i in range(len(rates)):
        actual = rates.iloc[[i]].reset_index(drop=True)
        year, name, pitch = years[i], names[i], pitches[i]
        p_year = year - 2
    
        g = g_pp.get((name, pitch))
        if g is None:
            continue
        subset = g[(g.game_year >= p_year) & (g.game_year <= year)].reset_index(drop=True)
        if subset.empty:
            continue
    
        avgs = overall_avgs(name, year, p_year, subset)
    
        if len(subset) < 3:
            age = int(actual.age.iloc[0])
            n2comp = 0
    
            if len(subset) == 1 or (len(subset) == 2 and subset.game_year.min() == p_year):
                est = comp_estimate(pitch, age - 1, age, actual)
                subset = (add_placeholder(subset, year - 1, age - 1) if est is None
                          else attach_comp(subset, est, name, year - 1, age - 1))
                n2comp = 1
    
            if len(subset) != 3:
                if n2comp:
                    subset = add_placeholder(subset, year - 2, age - 2)        # item 8: same fallback as batters
                else:
                    est = comp_estimate(pitch, age - 2, age - 1, subset.loc[[0]])
                    subset = (add_placeholder(subset, year - 2, age - 2) if est is None
                              else attach_comp(subset, est, name, year - 2, age - 2))
    
        row = actual.iloc[0].to_dict()
        row.update({f'{k}_n2': v for k, v in subset.iloc[0].drop(DROP).items()})
        row.update({f'{k}_n1': v for k, v in subset.iloc[1].drop(DROP).items()})
        row.update({f'{k}_avg': v for k, v in avgs.items()})
        rows.append(row)
    
    test = pd.DataFrame(rows)
    """
    test = pd.DataFrame()
    comp_columns = ['velo','spin_rate','extension','x_move','z_move','whiff','swing%','chase%']
    for i in range(len(rates)):
        n2comp = 0
        actual = pd.DataFrame(rates.loc[i]).T.reset_index(drop=True)
        year = rates.game_year[i]
        p_year = rates.game_year[i] - 2
        name = rates.pitcherid[i]
        pitch = rates.pitch_type[i]
        subset = rates_g.query('pitcherid == @name and game_year >= @p_year and game_year <= @year and pitch_type == @pitch').reset_index(drop=True)
        if subset.empty: continue 
        else: pass
        if len(subset) > 3:
            subset = rates_g.query('pitcherid == @name and game_year >= @p_year and game_year <= @year and pitch_type == @pitch').reset_index(drop=True)
        # getting the players overall average for their actual data
        if len(subset) == 1:avgs = subset
        else:
            avgs = subset.drop(columns=['game_year','pitch_type','p_throws']).groupby(['pitcher','pitcherid']).mean().round(2).reset_index()
        if len(subset) < 3:
            age_n1 = int(actual.age.values) - 1
            age = int(actual.age.values)
            if len(subset) == 1 or (len(subset) == 2 and min(subset.game_year) == p_year):
                check = rates_g.query('age == @age_n1 and game_year != 2026 and pitch_type == @pitch').reset_index(drop=True)
                if check.empty:
                    subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                    subset.game_year[1] = subset.game_year[1]-1
                    subset.age[1] = subset.age[1]-1
                    subset.bbe[1] = round(mean(rates_g.bbe))
                    subset.iloc[1:,5:24] = 1
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                    n2comp = 1
                else:
                    comp_list = pd.DataFrame()
                    for q in range(len(check)):
                        pid = check.pitcherid[q]
                        comp = rates_g.query('pitcherid == @pid and age == @age and pitch_type == @pitch')
                        if comp.empty:
                            continue
                        diff = abs((comp[comp_columns].values - actual[comp_columns].values).astype(float))
                        diff = pd.Series(float(sum(diff.flatten())),name='diff') 
                        pid = pd.Series(pid,name='pitcherid')
                        data = pd.concat([pid,diff],axis=1)
                        comp_list = pd.concat([comp_list,data],ignore_index=True)
                    if comp_list.empty:
                        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                        subset.game_year[1] = subset.game_year[1]-1
                        subset.age[1] = subset.age[1]-1
                        subset.bbe[1] = round(mean(rates_g.bbe))
                        subset.iloc[1:,5:24] = 1
                        subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        n2comp = 1
                    else:
                        comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(5)
                        check = check[check['pitcherid'].isin(comp_list.pitcherid)]
                        start = check.columns.get_loc('xwobacon')
                        end = check.columns.get_loc('hr')
                        avg_cols = check.columns[start:end+1].tolist()
                        weights = check['bbe']
                        result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                        result = result*0.75 + 0.25
                        result = result.round(2)
                        result['bbe'] = round(sum(check.bbe)/5)
                        result[['pitcherid','pitcher','game_year','age']] = name,subset.pitcher[0],(year-1),age_n1
                        subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        n2comp=1
            else:
                pass
            if len(subset) == 3:
                pass
            else:
                if n2comp == 1:
                    n2set = subset.iloc[:,:24].groupby(['pitcher','pitcherid','pitch_type','p_throws']).mean().reset_index()
                    n2set.iloc[:,5:24] = (n2set.iloc[:,5:24]*0.95).round(2)
                    n2set.game_year = subset.game_year[0]-1
                    n2set['age'] = subset.age[0]-1
                    subset.age[2] = subset.age[1]-1
                    n2set['bbe'] = round(mean(subset.bbe))
                    subset = pd.concat([subset,n2set],ignore_index=True)
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                else:
                    age_n1 -= 1
                    age -= 1
                    n1act = pd.DataFrame(subset.loc[0]).T
                    check = rates_g.query('age == @age_n1 and game_year != 2026 and pitch_type == @pitch').reset_index(drop=True)
                    if check.empty:
                        subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                        subset.game_year[2] = subset.game_year[2]-1
                        subset.age[2] = subset.age[2]-1
                        subset.bbe[2] = round(mean(rates_g.bbe))
                        subset.iloc[2:,5:24] = 1
                        subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                    else:
                        comp_list = pd.DataFrame()
                        for q in range(len(check)):
                            pid = check.pitcherid[q]
                            comp = rates_g.query('pitcherid == @pid and age == @age and pitch_type == @pitch')
                            if comp.empty:
                                continue
                            diff = abs((comp[comp_columns].values - n1act[comp_columns].values).astype(float))
                            diff = pd.Series(float(sum(diff.flatten())),name='diff') 
                            pid = pd.Series(pid,name='pitcherid')
                            pid = pd.Series(pid,name='pitcherid')
                            data = pd.concat([pid,diff],axis=1)
                            comp_list = pd.concat([comp_list,data],ignore_index=True)
                        if comp_list.empty:
                            subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                            subset.game_year[2] = subset.game_year[2]-1
                            subset.age[2] = subset.age[2]-1
                            subset.bbe[2] = round(mean(rates_g.bbe))
                            subset.iloc[2:,5:24] = 1
                            subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                        else:
                            comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(5)
                            check = check[check['pitcherid'].isin(comp_list.pitcherid)]
                            start = check.columns.get_loc('xwobacon')
                            end = check.columns.get_loc('hr')
                            avg_cols = check.columns[start:end+1].tolist()
                            weights = check['bbe']
                            result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                            result = result*0.75 + 0.25
                            result = result.round(2)
                            result['bbe'] = round(sum(check.bbe)/len(check))
                            result[['pitcherid','pitcher','game_year','age']] = name,subset.pitcher[0],(year-2),age_n1
                            subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
        else:
            pass
        rates_n2 = pd.DataFrame(subset.loc[0]).T
        rates_n2 = rates_n2.drop(columns=['pitcher','pitcherid','game_year'])
        rates_n2 = rates_n2.add_suffix('_n2').reset_index(drop=True)
        actual[rates_n2.columns] = rates_n2
        
        rates_n1 = pd.DataFrame(subset.loc[1]).T
        rates_n1 = rates_n1.drop(columns=['pitcher','pitcherid','game_year'])
        rates_n1 = rates_n1.add_suffix('_n1').reset_index(drop=True)
        actual[rates_n1.columns] = rates_n1
        #actual = actual.drop(columns=['bat_speed','bat_speed_n2','bat_speed_n1'])
        avgs = avgs.drop(columns=['pitcher','pitcherid'])
        avgs = avgs.add_suffix('_avg').reset_index(drop=True)
        actual[avgs.columns] = avgs
        test = pd.concat([test,actual],ignore_index=True)
    """
    test[['swing%','chase%','zcon%','ocon%']] = test[['swing%','chase%','zcon%','ocon%']].fillna(1)
    test = test.iloc[:,:94]
    test = test.drop(columns=['pitch_type_n1','pitch_type_n2','p_throws_n1','p_throws_n2'])
    test = test.replace([np.inf,np.inf],np.nan).dropna().reset_index(drop=True)
    test[['is_fastball','is_offspeed']] = 0
    for i in range(len(test)):
        if test.pitch_type[i] in ['FF','FC','SI']:
            test.is_fastball[i] = 1
        elif test.pitch_type[i] in ['CH','FO/FS','KN']:
            test.is_offspeed[i] = 1
        else:
            continue
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model("p_model.json")
    X = test.drop(columns=['game_year','pitcher','pitcherid','p_throws','pitch_type','pc'])
    expected_order = model.get_booster().feature_names
    X = X[expected_order] 
    test['pred_hr'] = model.predict(X).round(2)
    test = test[['pitcher','pitcherid','pitch_type','pc','pred_hr']]
    test = test.merge(outings,on=['pitcher','pitcherid'])
    test['pred_hr'] = test['pred_hr'].clip(lower=0.01)
    return test