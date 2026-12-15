# -*- coding: utf-8 -*-
"""
Created on Wed Feb 11 09:48:54 2026

@author: Brendan
"""

#%% Section 1: collect data

"""
Use the CSV "all_batters" and "all_pitchers" to collect data on players. This
data will be used to: 
    league average stats for each season
    "data comps" for extrapolating missing player data
    training set for our model that will be used to predict future HR performance
    creating date-specific ratings for historical matchups
"""

import pybaseball as bb
import pandas as pd
from numpy import nan
from pandas.errors import ParserError


hitters = pd.read_csv('all_batters.csv').query('year <= 2020') # need to split dataset into 2 for storage purposes
hitters = hitters.rename(columns={'last_name, first_name':'name','player_id':'playerid'}).sort_values(by='pa',ascending=False)
#names = hitters.groupby('player_id').agg(seasons =('name','count')).reset_index().query('seasons > 1')
#hitters = hitters[hitters['player_id'].isin(names['player_id'])].reset_index(drop=True)
hitters = hitters.drop_duplicates(subset=['name','playerid'], keep='first').reset_index(drop=True)
date_s = '2015-03-01'
date_f = '2020-10-01'
pitches = pd.DataFrame()
for i in range(len(hitters)):
    #year = int(hitters.year[i])
    try: stats = bb.statcast_batter(date_s,date_f,hitters.playerid[i])
    except ParserError: stats = bb.statcast_batter(date_s,date_f,hitters.playerid[i])
    stats = stats.query('game_type == "R"').dropna(subset='pitch_type')
    stats = stats[~stats['pitch_type'].isin(['SC','PO','CS','EP',nan,'AB','IN','FA','UN'])]
    stats['in_play'] = (stats['description'] == 'hit_into_play').astype(int)
    test = stats.groupby('game_year').agg(bip=('in_play','sum')).reset_index().query('bip >= 1')
    stats = stats[stats.game_year.isin(test.game_year)]
    """
    pas = len(stats.drop_duplicates(subset=['game_date','pitcher','inning'], keep='first').reset_index(drop=True))
    if pas >= 1500:
        pass
    else:
        continue
    """
    if stats.empty:
        continue
    stats = stats[['game_year','game_date','player_name','pitch_type','release_speed','events','description','stand','p_throws',
             'bb_type','zone','launch_speed','spin_axis','launch_angle','release_spin_rate','estimated_woba_using_speedangle','woba_value','hit_distance_sc',
             'launch_speed_angle','attack_angle','attack_direction','swing_path_tilt','age_bat','age_pit','bat_speed','swing_length','hc_x','hc_y','pitcher']]
    stats['playerid'] = hitters.playerid[i]
    pitches = pd.concat([pitches,stats],ignore_index=True)
pitches = pitches.drop_duplicates().reset_index(drop=True)
pitches.to_csv('pitches_b1.csv',index=False)

#%% same process, but for pitchers
import pybaseball as bb
import pandas as pd
from numpy import nan
from pandas.errors import ParserError

pitchers = pd.read_csv('all_pitchers.csv').query('year <= 2020')
pitchers = pitchers.rename(columns={'last_name, first_name':'name','player_id':'playerid'}).sort_values(by='pa',ascending=False).reset_index(drop=True)
#names = pitchers.groupby('player_id').agg(seasons =('name','count')).reset_index().query('seasons > 1')
#pitchers = pitchers[pitchers['player_id'].isin(names['player_id'])].reset_index(drop=True)
pitchers = pitchers.drop_duplicates(subset=['name','playerid'], keep='first').reset_index(drop=True)
#pitches_b = pd.read_csv('pitches_p2.csv')
date_s = '2015-03-01'
date_f = '2020-11-01'
pitches = pd.DataFrame()
for i in range(len(pitchers)):
    try: stats = bb.statcast_pitcher(date_s,date_f,pitchers.playerid[i])
    except ParserError: stats = bb.statcast_pitcher(date_s,date_f,pitchers.playerid[i])
    if stats.empty:
        continue
    stats = stats.query('game_type == "R"').dropna(subset='pitch_type')
    stats = stats[~stats['pitch_type'].isin(['SC','PO','CS','EP',nan,'AB','IN'])]
    #test = stats.query('description == "hit_into_play"')
    #test = test.groupby('pitch_type').agg(bbe=('pitch_type','size')).reset_index().query('bbe >= 10')
    #stats = stats[stats['pitch_type'].isin(test.pitch_type)]
    if stats.empty:
        continue
    else:
        pass
    stats = stats[['pitcher','game_year','game_date','player_name','pitch_type','release_speed','events','description','stand','p_throws','release_pos_z','release_pos_x','pfx_x','pfx_z',
             'bb_type','zone','launch_speed','spin_axis','launch_angle','release_spin_rate','release_extension','estimated_woba_using_speedangle','hit_distance_sc','n_priorpa_thisgame_player_at_bat',
             'launch_speed_angle','attack_angle','attack_direction','swing_path_tilt','age_bat','age_pit','bat_speed','swing_length','at_bat_number','arm_angle','n_thruorder_pitcher','outs_when_up','inning','batter','home_team','hc_x','hc_y']]
    pitches = pd.concat([pitches,stats],ignore_index=True)
    
pitches = pitches.reset_index().drop(columns='index').drop_duplicates()
pitches.to_csv('pitches_p1.csv',index=False)

#%% Section 2: altering datasets

"""
After collecting data, we must add/edit some columns
"""

# pitchers
import pandas as pd
from unidecode import unidecode
from numpy import select,nan,inf, pi, arctan
from statistics import mean
pitchers = pd.read_csv('pitches_p.csv')

# Removing bunts from the analysis, would screw up ev and la metrics

pitchers = pitchers[~(pitchers['description'].str.contains('bunt', case=False))]
pitchers = pitchers[~pitchers['events'].isin(['sac_bunt','sac_bunt_double_play'])]

#remove intent_ball, velo would be messed up

pitchers = pitchers[~(pitchers['description'].str.contains('intent_ball', case=False))]

# distinction between blocked or not and foul_tip/swinging_strike doesn't matter

pitchers['description'] = pitchers['description'].str.replace('swinging_strike_blocked', 'swinging_strike')
pitchers['description'] = pitchers['description'].str.replace('blocked_ball', 'ball')
pitchers['description'] = pitchers['description'].str.replace('foul_tip', 'swinging_strike') 

# discovered that bb_types were not correct so changed them manually
"""
pitchers = pitchers.reset_index().drop(columns='index')
conditions = [pitchers['launch_angle'].isna(),
pitchers['launch_angle'] < 10,
(pitchers['launch_angle'] >= 10) & (pitchers['launch_angle'] < 25),
(pitchers['launch_angle'] >= 25) & (pitchers['launch_angle'] < 50),
pitchers['launch_angle'] >= 50]
choices = ['nan','ground_ball','line_drive','fly_ball','popup']
pitchers['bb_type'] = select(conditions, choices,default='nan')
pitchers['bb_type'].replace('nan',pitchers['launch_angle'][1], inplace = True)
pitchers = pitchers.reset_index().drop(columns='index')
"""
# making feature calculation easier

pitchers['in_play'] = (pitchers['description'] == 'hit_into_play').astype(int)
pitchers['barrel'] = (pitchers['launch_speed_angle'] == 6).astype(int)
pitchers['weak'] = (pitchers['launch_speed_angle'].isin([1,2])).astype(int)
pitchers['fly_ball'] = pitchers.apply(lambda row: 1 if row['bb_type'] == 'fly_ball' and row['description'] != 'foul' else 0, axis = 1)
pitchers['ground_ball'] = pitchers.apply(lambda row: 1 if row['bb_type'] == 'ground_ball' and row['description'] != 'foul' else 0, axis = 1)
pitchers['line_drive'] = pitchers.apply(lambda row: 1 if row['bb_type'] == 'line_drive' and row['description'] != 'foul' else 0, axis = 1)
pitchers['whiff'] = (pitchers['description'] == 'swinging_strike').astype(int)
pitchers['swing'] = (pitchers['description'].isin(['swinging_strike','hit_into_play','foul'])).astype(int)
pitchers['home_run'] = (pitchers['events'] == 'home_run').astype(int)
pitchers['hh'] = (pitchers['launch_speed'] >= 95).astype(int)
pitchers['in_zone'] = (pitchers['zone'] < 10).astype(int)
pitchers['chase'] = pitchers.apply(lambda row: 1 if row['swing'] == 1 and row['in_zone'] == 0 else 0, axis = 1)
pitchers['spray_angle'] = -0.75 * (180/pi) * arctan((pitchers['hc_x'] - 125.42) / (198.27 - pitchers['hc_y']))
#batters['pull_air'] = batters.apply(lambda row: 1 if row['attack_direction']  < -9 and row['ground_ball'] == 0 and row['in_play'] == 1 else 0, axis = 1)
pitchers['p_zone'] = pitchers.apply(lambda row: 1 if row['launch_angle'] >= 23.0 and row['launch_angle'] <= 32.0 else 0, axis = 1)

pitchers['spray_angle'] = pitchers.apply(lambda row: (row['spray_angle']*-1) if row['stand'] == 'R' else (row['spray_angle']*1),axis = 1)
pitchers['z_con'] = pitchers.apply(lambda row: 1 if row['chase'] == 0 and row['swing'] == 1 and row['whiff'] == 0 else 0, axis = 1)
pitchers['zswing'] = pitchers.apply(lambda row: 1 if row['in_zone'] == 1 and row['swing'] == 1 else 0, axis = 1)
pitchers['o_con'] = pitchers.apply(lambda row: 1 if row['chase'] == 1 and row['swing'] == 1 and row['whiff'] == 0 else 0, axis = 1)
pitchers['player_name'] = pitchers['player_name'].apply(unidecode).str.replace(' Jr.', '', regex=True, case=False)
# horizontal movement changes on handedness, so I take absolute value
#pitchers['pfx_x'] = abs(pitchers.pfx_x)
pitchers.to_csv('pitches_p.csv',index=False)

# batters
batters = pd.read_csv('pitches_b2.csv')

# Removing bunts from the analysis, would screw up ev and la metrics
batters = batters[~(batters['description'].str.contains('bunt', case=False))]
#remove intent_ball, velo would be messed up
batters = batters[~(batters['description'].str.contains('intent_ball', case=False))]
# distinction between blocked or not and foul_tip/swinging_strike doesn't matter
batters['description'] = batters['description'].str.replace('swinging_strike_blocked', 'swinging_strike')
batters['description'] = batters['description'].str.replace('blocked_ball', 'ball')
batters['description'] = batters['description'].str.replace('foul_tip', 'swinging_strike') 

# discovered that bb_types were not correct so changed them manually
"""
batters = batters.reset_index().drop(columns='index')
conditions = [batters['launch_angle'].isna(),
batters['launch_angle'] < 10,
(batters['launch_angle'] >= 10) & (batters['launch_angle'] < 15),
(batters['launch_angle'] >= 15) & (batters['launch_angle'] < 50),
batters['launch_angle'] >= 50]
choices = ['nan','ground_ball','line_drive','fly_ball','popup']
batters['bb_type'] = select(conditions, choices,default='nan')
batters['bb_type'].replace('nan',batters['launch_angle'][1], inplace = True)
"""
batters = batters[~batters['events'].isin(['sac_bunt','sac_bunt_double_play'])]
batters = batters.reset_index().drop(columns='index')

batters['in_play'] = (batters['description'] == 'hit_into_play').astype(int)
batters['barrel'] = (batters['launch_speed_angle'] == 6).astype(int)
batters['weak'] = (batters['launch_speed_angle'].isin([1,2])).astype(int)
batters['fly_ball'] = batters.apply(lambda row: 1 if row['bb_type'] == 'fly_ball' and row['description'] != 'foul' else 0, axis = 1)
batters['ground_ball'] = batters.apply(lambda row: 1 if row['bb_type'] == 'ground_ball' and row['description'] != 'foul' else 0, axis = 1)
batters['line_drive'] = batters.apply(lambda row: 1 if row['bb_type'] == 'line_drive' and row['description'] != 'foul' else 0, axis = 1)
batters['whiff'] = (batters['description'] == 'swinging_strike').astype(int)
batters['swing'] = (batters['description'].isin(['swinging_strike','hit_into_play','foul'])).astype(int)
batters['home_run'] = (batters['events'] == 'home_run').astype(int)
batters['hh'] = (batters['launch_speed'] >= 95).astype(int)
batters['in_zone'] = (batters['zone'] < 10).astype(int)
batters['chase'] = batters.apply(lambda row: 1 if row['swing'] == 1 and row['in_zone'] == 0 else 0, axis = 1)
batters['spray_angle'] = -0.75 * (180/pi) * arctan((batters['hc_x'] - 125.42) / (198.27 - batters['hc_y']))
#batters['pull_air'] = batters.apply(lambda row: 1 if row['attack_direction']  < -9 and row['ground_ball'] == 0 and row['in_play'] == 1 else 0, axis = 1)
batters['p_zone'] = batters.apply(lambda row: 1 if row['launch_angle'] >= 23.0 and row['launch_angle'] <= 32.0 else 0, axis = 1)

batters['spray_angle'] = batters.apply(lambda row: (row['spray_angle']*-1) if row['stand'] == 'R' else (row['spray_angle']*1),axis = 1)
batters['z_con'] = batters.apply(lambda row: 1 if row['chase'] == 0 and row['swing'] == 1 and row['whiff'] == 0 else 0, axis = 1)
batters['zswing'] = batters.apply(lambda row: 1 if row['in_zone'] == 1 and row['swing'] == 1 else 0, axis = 1)
batters['o_con'] = batters.apply(lambda row: 1 if row['chase'] == 1 and row['swing'] == 1 and row['whiff'] == 0 else 0, axis = 1)
batters['player_name'] = batters['player_name'].apply(unidecode).str.replace(' Jr.', '', regex=True, case=False)

batters.to_csv('pitches_b2.csv',index=False)
#%% Section 3: creating our "training" data (BATTERS)

"""
for this section, we will take our data and create a training sample for later on.
Note that later, when we use this data in our UDF, it will be smaller than our
test data. That is because the test data is operating on the pitch level, whereas this
data will be a hitter/pitcher's full body of work to ensure the feature values
are more realistic.
"""


"""
09/09/2026

We are going to widen the dataframe to have our features from the past 3 seasons
how to fill in missing data:
    for vets, 5 year average + some age regression ?
    for rooks (much more common), use age averages and then extrapolate based off what data we do have (50% league average too?)
        or find similar player profiles and use those players aggregate performance from year n-1
    need to include BBE total, not going to set a minimum
"""

import pandas as pd
from numpy import nan, inf
batters = pd.read_csv('pitches_b2.csv')
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
#fbb['new_bb'] = fbb.apply(lambda row: 1 if row['bat_speed'] > 0 else 0,axis=1)
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)

# get league averages for all stats based on solely game year

grouped = batters.groupby('game_year').agg(
hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
barrels =('barrel','sum'),
poorly_hit=('weak','sum'),
fly_ball =('fly_ball','sum'),
ground_ball =('ground_ball','sum'),
line_drive =('line_drive','sum'),
whiff =('whiff','sum'),
chase=('chase','sum'),
zswing =('zswing','sum'),
zone = ('in_zone','sum'),
zcon =('z_con','sum'),
ocon = ('o_con','sum'),
home_run =('home_run','sum'),
bip=('in_play','sum'),
pitch_count=('pitch_type', 'size'),
age=('age_bat','mean')
).reset_index()

xgrouped = fbb.groupby('game_year').agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
#bat_speed=('bat_speed','mean'), #only factored on bip to ensure mostly competitve swings
pull_air=('pull_air','sum'),
ev=('launch_speed','mean'),
la=('p_zone','mean'),
count=('pitch_type','size')).reset_index()
xgrouped = xgrouped.fillna(0)
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['count'],3)
xgrouped = xgrouped[['game_year','pull_air','xwobacon','max_ev','ev','la']]
grouped = grouped.merge(xgrouped,on='game_year')
grouped['pa'] = 0
for i in range(len(grouped)):
    year = grouped.game_year[i]
    check = batters.query('game_year == @year')
    grouped.pa[i] = len(check.dropna(subset='events'))
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
rates2 = grouped[['game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates2[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
rates2['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates2['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates2['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates2['hr'] = round((grouped['home_run'])/grouped['pa'],4)*100
rates2['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates2['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates2['swing%'] = round((grouped['swing'])/(grouped['zone']),3)*100
rates2['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates2['zcon%'] = round((grouped['zcon'])/(grouped['swing']),3)*100
rates2['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
# now based on player and year

grouped = batters.groupby(['player_name','playerid', 'game_year']).agg(
hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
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
home_run =('home_run','sum'),
bip=('in_play','sum'),
pitch_count=('pitch_type', 'size'),
age=('age_bat','mean')
).reset_index()

xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
#bat_speed=('bat_speed','mean'), #only factored on bip to ensure mostly competitve swings
pull_air=('pull_air','sum'),
ev=('launch_speed','mean'),
la=('p_zone','mean'),
count=('pitch_type','size'),
new_count=('in_play','sum')).reset_index()
xgrouped = xgrouped.fillna(0)
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['new_count'],3)
xgrouped = xgrouped[['player_name','playerid','game_year','pull_air','xwobacon','max_ev','ev','la']]

grouped = grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])

grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])

f_group = grouped.query('game_year >= 2017 and bip >= 210').reset_index(drop=True)
f_group['post_hr'] = 0
f_group['pre_pa'] = 0
f_group['post_pa'] = 0
while min(f_group.post_pa) <= 200:
    for i in range(len(f_group)):
        if f_group.post_pa[i] > 225:
            continue
        else:
            pass
        try:
            name = f_group.playerid[i]
            year = f_group.game_year[i]
            check = batters.query('playerid == @name and game_year == @year')
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-200)).idxmax()+1
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)
        except ValueError:
            name = f_group.playerid[i]
            year = f_group.game_year[i]
            check = batters.query('playerid == @name and game_year == @year and in_play == 1')
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-200)).idxmax()+1
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)


rates = f_group[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr','post_hr']] = 0
rates['whiff'] = round(f_group['whiff']/f_group['swing'],3)*100
rates['hh'] = round(f_group['hh']/f_group['bip'],3)*100
rates['ld'] = round((f_group['line_drive'])/f_group['bip'],3)*100
rates['hr'] = round((f_group['home_run'])/f_group['pre_pa'],3)*100
rates['post_hr'] = round((f_group['post_hr'])/f_group['post_pa'],3)*100
rates['barrel'] = round((f_group['barrels'])/f_group['bip'],3)*100
rates['weak'] = round((f_group['poorly_hit'])/f_group['bip'],3)*100
rates['swing%'] = round((f_group['zswing'])/(f_group['zone']),3)*100
rates['chase%'] = round((f_group['chase'])/(f_group['pitch_count']-f_group['zone']),3)*100
rates['zcon%'] = round((f_group['zcon'])/(f_group['zswing']),3)*100
rates['ocon%'] = round((f_group['ocon'])/f_group['chase'],3)*100
rates['age'] = f_group.age

#%%
import pandas as pd
from statistics import mean
from numpy import average
batters = pd.read_csv('pitches_b2.csv')
bat_20 = pd.read_csv('pitches_b.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
#fbb['new_bb'] = fbb.apply(lambda row: 1 if row['bat_speed'] > 0 else 0,axis=1)
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)

del bat_20
rates = pd.read_csv('1520_test_0912.csv')
rates_20 = pd.read_csv('2126_test_0912.csv')
rates=pd.concat([rates,rates_20],ignore_index=False).reset_index(drop=True)
del rates_20
rates2=pd.read_csv('league_avg_rates_1526_0912.csv')
rates = rates.drop(columns=['pitch_count','bip','swing'])
rates2 = rates2.drop(columns=['pitch_count','bip','swing'])

grouped = batters.groupby(['player_name','playerid', 'game_year']).agg(
hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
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
home_run =('home_run','sum'),
bip=('in_play','sum'),
pitch_count=('pitch_type', 'size'),
age=('age_bat','mean')
).reset_index()

xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
#bat_speed=('bat_speed','mean'), #only factored on bip to ensure mostly competitve swings
pull_air=('pull_air','sum'),
ev=('launch_speed','mean'),
la=('p_zone','mean'),
count=('pitch_type','size'),
new_count=('in_play','sum')).reset_index()
xgrouped = xgrouped.fillna(0)
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['new_count'],3)
xgrouped = xgrouped[['player_name','playerid','game_year','pull_air','xwobacon','max_ev','ev','la']]

grouped = grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])

grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
grouped['pa'] = 0
for i in range(len(grouped)):
    year = grouped.game_year[i]
    name = grouped.playerid[i]
    check = batters.query('game_year == @year and playerid==@name')
    grouped.pa[i] = len(check.dropna(subset='events'))
rates_g = grouped[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates_g[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
rates_g['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates_g['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates_g['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates_g['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates_g['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates_g['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates_g['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates_g['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates_g['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates_g['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates_g['age'] = grouped.age

rates = rates.drop(columns=['pitch_count','bip','swing'])

for i in range(len(rates)):
    year = rates.game_year[i]
    subset = rates2.query('game_year == @year').reset_index(drop=True)
    rates.iloc[i,3:19] = (rates.iloc[i,3:19]/subset.iloc[:,1:]).astype(float).round(2)

rates_g = rates_g.replace([inf,-inf],nan).dropna().reset_index(drop=True)
rates_g.to_csv('nontest_ratesfor_playercomp_0913.csv',index=False)
# getting every player's total average

"""
need to get averages I think
"""
rates_g = pd.read_csv('nontest_ratesfor_playercomp_0913.csv')
rates = pd.read_csv('1526_test_withcomp_WIP_0913.csv')

test = pd.DataFrame()
for i in range(len(rates)):
    actual = pd.DataFrame(rates.loc[i]).T.reset_index(drop=True)
    year = rates.game_year[i]
    p_year = rates.game_year[i] - 2
    name = rates.playerid[i]
    subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if subset.empty: continue 
    else: pass
    if len(subset) > 3:
        subset = grouped.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if len(subset) < 3:
        if len(subset) == 1 or (len(subset) == 2 and min(subset.game_year) == p_year) :
            age_n1 = int(actual.age.values) - 1
            age = int(actual.age.values)
            check = rates_g.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[1] = subset.game_year[1]-1
                subset.age[1] = subset.age[1]-1
                subset.bip[1] = round(mean(rates_g.bip))
                subset.iloc[1:,3:19] = 1
                subset.max_ev[1] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp = rates_g.query('playerid == @pid and age == @age')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,3:19].values - actual.iloc[:,3:19].values).astype(float))
                    diff = pd.Series(float(mean(diff.flatten())),name='diff') 
                    pid = pd.Series(pid,name='playerid')
                    data = pd.concat([pid,diff],axis=1)
                    comp_list = pd.concat([comp_list,data],ignore_index=True)
                comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(3)
                check = check[check['playerid'].isin(comp_list.playerid)]
                start = check.columns.get_loc('xwobacon')
                end = check.columns.get_loc('hr')
                avg_cols = check.columns[start:end+1].tolist()
                weights = check['bip']
                result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                result = result*0.75 + 0.25
                result = result.round(2)
                result['bip'] = round(sum(check.bip)/3)
                result[['playerid','player_name','game_year','age']] = name,subset.player_name[0],(year-1),age_n1
                subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
        else:
            pass
        if len(subset) == 3:
            pass
        else:
            age_n1 = int(actual.age.values) - 2
            check = rates_g.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[2] = subset.game_year[2]-1
                subset.age[2] = subset.age[2]-1
                subset.bip[2] = round(mean(rates_g.bip))
                subset.iloc[2:,3:19] = 1
                subset.max_ev[2] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                age = age_n1+1
                n1_actual = pd.DataFrame(subset.loc[0]).T.reset_index(drop=True)
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp = rates_g.query('playerid == @pid and age == @age')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,3:19].values - n1_actual.iloc[:,3:19].values).astype(float))
                    diff = pd.Series(float(mean(diff.flatten())),name='diff') 
                    pid = pd.Series(pid,name='playerid')
                    data = pd.concat([pid,diff],axis=1)
                    comp_list = pd.concat([comp_list,data],ignore_index=True)
                comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(3)
                check = check[check['playerid'].isin(comp_list.playerid)]
                start = check.columns.get_loc('xwobacon')
                end = check.columns.get_loc('hr')
                avg_cols = check.columns[start:end+1].tolist()
                weights = check['bip']
                result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                result = result*0.75 + 0.25
                result = result.round(2)
                result['bip'] = round(sum(check.bip)/3)
                result[['playerid','player_name','game_year','age']] = name,subset.player_name[0],(year-2),age_n1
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
    actual['bip'] = subset.bip[2]
    test = pd.concat([test,actual],ignore_index=True)

test.to_csv('new_model_test_09_14_norm_statcomp.csv',index=False)
#%%

rates2=pd.read_csv('league_avg_rates_1526_0912.csv')
for i in range(len(rates)):
    year = rates.game_year[i]
    subset = rates2.query('game_year == @year')
    rates.post_hr[i] = (rates.post_hr[i]/subset.hr.values).astype(float).round(2)
#%% model tests
import pandas as pd
import numpy as np
from statistics import mean
#from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt    
import xgboost as xgb
from sklearn.metrics import r2_score
#from sklearn.linear_model import LassoCV
rates = pd.read_csv('new_model_test_09_14_norm_statcomp.csv')
rates = rates.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)
# testing different methods for best rmse
X = rates.drop(columns=['game_year','player_name','playerid','post_hr'])
y = rates.post_hr
#poly = PolynomialFeatures(degree=2, include_bias=False)
#X_poly = poly.fit_transform(X_b)
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.75,random_state=33)
"""
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, random_state=42)
model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=4, # max number of splits for each tree
    subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # simzilar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse",
)
model = model.fit(
    X_tr, y_tr,
    #eval_set=[(X_val, y_val)], # used to check if early stopping is needed
    verbose=False
)"""

model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42)
model = model.fit(X_tr, y_tr)
new_hr = model.predict(X_te).round(2)
sqrt(mean_squared_error(y_te, new_hr))/mean(y)
r2_score(new_hr, y_te)
"""
Solid metrics:
    0.52 r-squared
    29.5% RMSE margin of error
    this is including 2015-2026 ad noirmalizing our y variable
with 400+ entries using stat comps for prior seasons, the metrics are
    0.51 r-squared
    29.6% RMSE margin of error
virtually no difference, good to progress with that
"""
import shap
explainer = shap.TreeExplainer(model)
shap.summary_plot(explainer(X_te), X_te)
#%%
"""
# 0.19

# method 2: polynomial with no bat tracking
X = rates.drop(columns=['game_year','player_name','playerid','hr','bat_speed','pull_air'])
poly = PolynomialFeatures(degree=2, include_bias=False)
y = rates.hr.loc[X.index]
X_poly = poly.fit_transform(X)
X_tr,X_te,y_tr,y_te = train_test_split(X_poly,y,train_size=.70,random_state=33)
result = LassoCV(cv=5, random_state=79, max_iter=10000)
result = result.fit(X_tr, y_tr)
new_hr = result.predict(X_te).round(2)

sqrt(mean_squared_error(y_te, new_hr))
# .22

# method 3: bat tracking with regular lasso WINNER
X = rates.drop(columns=['game_year','player_name','playerid','hr'])
X_b = X.query('bat_speed > 0')
y = rates.hr.loc[X_b.index]
X_tr,X_te,y_tr,y_te = train_test_split(X_b,y,train_size=.70,random_state=33)
result = LassoCV(cv=5, random_state=79, max_iter=10000)
result = result.fit(X_tr, y_tr)
new_hr = result.predict(X_te).round(2)

sqrt(mean_squared_error(y_te, new_hr))
# 0.19

# method 4: no bat tracking, no polynomials
X = rates.drop(columns=['game_year','player_name','playerid','hr','bat_speed','pull_air'])
y = rates.hr.loc[X.index]
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
result = LassoCV(cv=5, random_state=79, max_iter=10000)
result = result.fit(X_tr, y_tr)
new_hr = result.predict(X_te).round(2)

sqrt(mean_squared_error(y_te, new_hr))
#0.22
"""
#%% creating our "training" data (Pitchers)

"""
for this section, we will take our data and create a training sample for later on.
Unlike batters, the value of our features will likely change based on the pitch
type, so we will be measuring these pitch by pitch instead of as an overall
body of work"""
import pandas as pd
from numpy import inf, nan
pitchers = pd.read_csv('pitches_p.csv')
pitchers_2 = pd.read_csv('pitches_p2.csv')
pitchers = pd.concat([pitchers,pitchers_2],ignore_index=True)
pitchers = pitchers.drop_duplicates().reset_index(drop=True)
pitchers['pitch_type'] = pitchers['pitch_type'].replace({'FO': 'FO/FS', 'FS': 'FO/FS'})
pitchers = pitchers[~(((pitchers['pitch_type'] == 'KN') & (pitchers['p_throws'] == 'L')) | ((pitchers['pitch_type'] == 'FA')))]
del pitchers_2
# only have 1 forkball pitcher so combining stats to get adequate sample
fbb = pitchers.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
#fbb['new_bb'] = fbb.apply(lambda row: 1 if row['bat_speed'] > 0 else 0,axis=1)
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)

# get league averages for all stats based on solely game year


grouped = pitchers.groupby(['player_name','playerid', 'game_year', 'pitch_type','p_throws']).agg(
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
age=('age_pit','mean')).reset_index()


xgrouped = fbb.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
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
xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','pull_air','xwobacon','ev','la']]
grouped = grouped.merge(xgrouped,on=['player_name','playerid','game_year','pitch_type'])


#grouped = grouped.query('bip >= 75')
#grouped = grouped.dropna(subset=['velo','spin_rate'])
grouped = grouped.round({'spin_rate': 0, 'velo': 1, 'x_move': 2, 'z_move': 2})
grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
f_group = grouped.query('game_year >= 2017 and bip >= 110').reset_index(drop=True)
f_group['post_hr'] = 0
f_group['pre_pa'] = 0
f_group['post_pa'] = 0
while min(f_group.post_pa) <= 100:
    for i in range(len(f_group)):
        if f_group.post_pa[i] > 115:
            continue
        else:
            pass
        try:
            name = f_group.playerid[i]
            year = f_group.game_year[i]
            pitch = f_group.pitch_type[i]
            check = pitchers.query('playerid == @name and game_year == @year and pitch_type == @pitch')
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-100)).idxmax()+1
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)
        except ValueError:
            name = f_group.playerid[i]
            year = f_group.game_year[i]
            pitch = f_group.pitch_type[i]
            check = pitchers.query('playerid == @name and game_year == @year and pitch_type == @pitch')
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-100)).idxmax()+1
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)




rates = f_group[['player_name','playerid','game_year','pitch_type','p_throws','xwobacon',
             'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
rates[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr','post_hr']] = 0
rates['whiff'] = round(f_group['whiff']/f_group['swing'],3)*100
rates['hh'] = round(f_group['hh']/f_group['bip'],3)*100
rates['ld'] = round((f_group['line_drive'])/f_group['bip'],3)*100
rates['hr'] = round((f_group['home_run'])/f_group['pre_pa'],3)*100
rates['post_hr'] = round((f_group['post_hr'])/f_group['post_pa'],3)*100
rates['barrel'] = round((f_group['barrels'])/f_group['bip'],3)*100
rates['weak'] = round((f_group['poorly_hit'])/f_group['bip'],3)*100
rates['swing%'] = round((f_group['zswing'])/(f_group['zone']),3)*100
rates['chase%'] = round((f_group['chase'])/(f_group['pitch_count']-f_group['zone']),3)*100
rates['zcon%'] = round((f_group['zcon'])/(f_group['zswing']),3)*100
rates['ocon%'] = round((f_group['ocon'])/f_group['chase'],3)*100
rates['age'] = f_group.age

rates.to_csv('1526_fortest_nonorm_0916.csv',index=False)


grouped = pitchers.groupby(['pitch_type','p_throws','game_year']).agg(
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
pitch_count=('pitch_type','size')).reset_index()


grouped['pa'] = 0
for i in range(len(grouped)):
    year = grouped.game_year[i]
    hand = grouped.p_throws[i]
    pitch = grouped.pitch_type[i]
    check = pitchers.query('game_year == @year and p_throws == @hand and pitch_type == @pitch')
    grouped.pa[i] = len(check.dropna(subset='events'))

grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])

xgrouped = fbb.groupby(['game_year','pitch_type','p_throws']).agg(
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
xgrouped = xgrouped[['p_throws','game_year','pitch_type','pull_air','xwobacon','ev','la']]
grouped = grouped.merge(xgrouped,on=['p_throws','game_year','pitch_type'])




rates2 = grouped[['game_year','pitch_type','p_throws','xwobacon',
             'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
rates2[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
rates2['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates2['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates2['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates2['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates2['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates2['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates2['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates2['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates2['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates2['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates2.to_csv('pitcher_year_hand_avg_0916.csv',index=False)


rates = rates.drop(columns=['pitch_count','bip','swing'])
rates2 = rates2.drop(columns=['pitch_count','bip','swing'])
for i in range(len(rates)):
    year = rates.game_year[i]
    pitch = rates.pitch_type[i]
    throws = rates.p_throws[i]
    subset = rates2.query('game_year == @year and pitch_type == @pitch and p_throws == @throws').reset_index(drop=True)
    rates.iloc[i,5:24] = (rates.iloc[i,5:24]/subset.iloc[:,3:]).astype(float).round(2)
    rates.post_hr[i] = (rates.post_hr[i]/subset.hr[0]).astype(float).round(2)
rates.to_csv('1526_fortest_0916.csv',index=False)
#%%
import pandas as pd
batters = pd.read_csv('pitches_p2.csv')
bat_20 = pd.read_csv('pitches_p.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
batters['pitch_type'] = batters['pitch_type'].replace({'FO': 'FO/FS', 'FS': 'FO/FS'})
batters = batters[~(((batters['pitch_type'] == 'KN') & (batters['p_throws'] == 'L')) | ((batters['pitch_type'] == 'FA')))]
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
#fbb['new_bb'] = fbb.apply(lambda row: 1 if row['bat_speed'] > 0 else 0,axis=1)
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
del bat_20

rates = pd.read_csv('1526_fortest_0916.csv')
rates2=pd.read_csv('pitcher_year_hand_avg_0916.csv')
#rates = rates.drop(columns=['pitch_count','bip','swing'])
rates2 = rates2.drop(columns=['pitch_count','bip','swing'])

grouped = batters.groupby(['player_name','playerid', 'game_year', 'pitch_type','p_throws']).agg(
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
age=('age_pit','mean')).reset_index()


xgrouped = fbb.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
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
xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','pull_air','xwobacon','ev','la']]
grouped = grouped.merge(xgrouped,on=['player_name','playerid','game_year','pitch_type'])


#grouped = grouped.query('bip >= 75')
#grouped = grouped.dropna(subset=['velo','spin_rate'])
grouped = grouped.round({'spin_rate': 0, 'velo': 1, 'x_move': 2, 'z_move': 2})
grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
grouped = grouped.query('bip >= 10').reset_index(drop=True)
pas = batters[['playerid','game_year','pitch_type','events','batter','outs_when_up','inning']].dropna(subset='events')
pas = pas.drop_duplicates(subset=['batter','outs_when_up','inning','playerid','game_year','pitch_type'])
pas = pas.groupby(['game_year','playerid','pitch_type']).agg(pa=('pitch_type','size')).reset_index()
grouped = grouped.merge(pas,on=['playerid','game_year','pitch_type'])


rates_g = grouped[['player_name','playerid','game_year','pitch_type','p_throws','xwobacon',
             'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
rates_g[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
rates_g['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates_g['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates_g['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates_g['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates_g['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates_g['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates_g['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates_g['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates_g['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates_g['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates_g['age'] = grouped.age
rates_g['bbe'] = rates_g['bip']
rates_g = rates_g.drop(columns=['pitch_count','bip','swing'])
rates_g = rates_g.reset_index(drop=True)
for i in range(1,len(rates_g)):
    year = rates_g.game_year[i]
    pitch = rates_g.pitch_type[i]
    hand = rates_g.p_throws[i]
    subset = rates2.query('game_year == @year and p_throws==@hand and pitch_type==@pitch').reset_index(drop=True)
    try: rates_g.iloc[i,5:24] = (rates_g.iloc[i,5:24]/subset.iloc[:,3:]).astype(float).round(2)
    except ValueError: rates_g = rates_g.drop(i)
del year,pitch,hand,subset,i
from numpy import inf,nan
rates_g = rates_g.replace([inf,-inf],nan).dropna().reset_index(drop=True)
rates_g.to_csv('nontest_ratesfor_playercomp_0917_p.csv',index=False)
# getting every player's total average

"""
24727,
need to get averages I think
"""
#%%
import pandas as pd
from statistics import mean
from numpy import average
rates_g = pd.read_csv('nontest_ratesfor_playercomp_0917_p.csv')
rates = pd.read_csv('1526_fortest_0916.csv')

test = pd.DataFrame()
for i in range(len(rates)):
    actual = pd.DataFrame(rates.loc[i]).T.reset_index(drop=True)
    year = rates.game_year[i]
    p_year = rates.game_year[i] - 2
    name = rates.playerid[i]
    pitch = rates.pitch_type[i]
    subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year and pitch_type ==@pitch').reset_index(drop=True)
    if subset.empty: continue 
    else: pass
    if len(subset) > 3:
        subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if len(subset) < 3:
        if len(subset) == 1 or (len(subset) == 2 and min(subset.game_year) == p_year) :
            age_n1 = int(actual.age.values) - 1
            age = int(actual.age.values)
            check = rates_g.query('age == @age_n1 and game_year != 2026 and pitch_type == @pitch').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[1] = subset.game_year[1]-1
                subset.age[1] = subset.age[1]-1
                subset.bbe[1] = round(mean(rates_g.bbe))
                subset.iloc[1:,5:24] = 1
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp = rates_g.query('playerid == @pid and age == @age and pitch_type == @pitch')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,9:14].values - actual.iloc[:,9:14].values).astype(float))
                    diff = pd.Series(float(mean(diff.flatten())),name='diff') 
                    pid = pd.Series(pid,name='playerid')
                    data = pd.concat([pid,diff],axis=1)
                    comp_list = pd.concat([comp_list,data],ignore_index=True)
                comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(5)
                check = check[check['playerid'].isin(comp_list.playerid)]
                start = check.columns.get_loc('xwobacon')
                end = check.columns.get_loc('hr')
                avg_cols = check.columns[start:end+1].tolist()
                weights = check['bbe']
                result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                result = result*0.75 + 0.25
                result = result.round(2)
                result['bbe'] = round(sum(check.bbe)/5)
                result[['playerid','player_name','game_year','age']] = name,subset.player_name[0],(year-1),age_n1
                subset = pd.concat([subset,result],ignore_index=True).sort_values(by='game_year',ascending=True).reset_index(drop=True)
        else:
            pass
        if len(subset) == 3:
            pass
        else:
            age_n1 = int(actual.age.values) - 2
            check = rates_g.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[2] = subset.game_year[2]-1
                subset.age[2] = subset.age[2]-1
                subset.bbe[2] = round(mean(rates_g.bbe))
                subset.iloc[2:,5:24] = 1
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                age = age_n1+1
                n1_actual = pd.DataFrame(subset.loc[0]).T.reset_index(drop=True)
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp = rates_g.query('playerid == @pid and age == @age')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,9:14].values - n1_actual.iloc[:,9:14].values).astype(float))
                    diff = pd.Series(float(mean(diff.flatten())),name='diff') 
                    pid = pd.Series(pid,name='playerid')
                    data = pd.concat([pid,diff],axis=1)
                    comp_list = pd.concat([comp_list,data],ignore_index=True)
                comp_list = comp_list.drop_duplicates().sort_values(by='diff',ascending=True).reset_index(drop=True).head(3)
                check = check[check['playerid'].isin(comp_list.playerid)]
                start = check.columns.get_loc('xwobacon')
                end = check.columns.get_loc('hr')
                avg_cols = check.columns[start:end+1].tolist()
                weights = check['bbe']
                result = pd.DataFrame({col: [average(check[col], weights=weights)] for col in avg_cols})
                result = result*0.75 + 0.25
                result = result.round(2)
                result['bbe'] = round(sum(check.bbe)/3)
                result[['playerid','player_name','game_year','age']] = name,subset.player_name[0],(year-2),age_n1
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
    actual['bbe'] = subset.bbe[2]
    test = pd.concat([test,actual],ignore_index=True)

test = test.drop(columns=['pitch_type_n1','pitch_type_n2','p_throws_n1','p_throws_n2'])
test.to_csv('pitcher_test_datacomp_0917.csv',index=False)
#%% model tests
import pandas as pd
import numpy as np
from statistics import mean
#from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt    
import xgboost as xgb
from sklearn.metrics import r2_score
#from sklearn.linear_model import LassoCV
prates = pd.read_csv('pitcher_test_datacomp_0917.csv')
rates[['is_fastball','is_offspeed']] = 0
pitch_list = list(rates.pitch_type.unique())
for i in range(len(rates)):
    if rates.pitch_type[i] in ['FF','FC','SI']:
        rates.is_fastball[i] = 1
    elif rates.pitch_type[i] in ['CH','FO/FS','KN']:
        rates.is_offspeed[i] = 1
    else:
        continue

rates = rates.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)
# testing different methods for best rmse
X = rates.drop(columns=['game_year','player_name','playerid','p_throws','pitch_type','post_hr'])
y = rates.post_hr
#poly = PolynomialFeatures(degree=2, include_bias=False)
#X_poly = poly.fit_transform(X_b)
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42)
model = model.fit(X_tr, y_tr)
new_hr = model.predict(X_te).round(2)
#newer_hr = model.predict(X_tr).round(2)
sqrt(mean_squared_error(y_te, new_hr))/mean(y)
r2_score(y_te, new_hr)
"""
r2_score practically broke with no data comp (~1400 entries)
0.43 RMSE, -0.47 r2_score

Added entries with prior year data comps (~2200 entries)
0.41 RMSE, 0.36 r2_score
"""
import shap
explainer = shap.TreeExplainer(model)
shap.summary_plot(explainer(X_te), X_te)


#%% Section 4: Using 10 years of data to optimize weights for 3 years of data + league average
import pandas as pd
from statistics import mean
from numpy import sqrt
import numpy as np
from math import ceil
from scipy.optimize import minimize
from numpy import nan, inf
from sklearn.metrics import mean_squared_error
from math import sqrt 
batters = pd.read_csv('pitches_b.csv')
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
grouped = batters.groupby(['player_name','playerid', 'game_year']).agg(
hh=('hh', 'sum'),
barrels =('barrel','sum'),
poorly_hit=('weak','sum'),
fly_ball =('fly_ball','sum'),
ground_ball =('ground_ball','sum'),
line_drive =('line_drive','sum'),
whiff =('whiff','sum'),
chase=('chase','sum'),
swing =('swing','sum'),
home_run =('home_run','sum'),
bip=('in_play','sum'),
pitch_count=('pitch_type', 'size'),
age=('age_bat','mean')
).reset_index()

xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
count=('player_name','size')).reset_index()
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped = xgrouped[['player_name','playerid','game_year','xwobacon','max_ev']]
grouped = grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])
grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(grouped.set_index(['player_name','playerid', 'game_year']).index).values

grouped = grouped.query('fly_ball != 0 and ground_ball != 0')

# creating league averages for normalization of stats later on
# 2015-2020 is more like a randomish sample for creating stats, only
# hitters with 200+bbe included

lg_avg = batters.groupby('game_year').agg(
hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
barrels =('barrel','sum'),
poorly_hit=('weak','sum'),
fly_ball =('fly_ball','sum'),
ground_ball =('ground_ball','sum'),
line_drive =('line_drive','sum'),
whiff =('whiff','sum'),
chase=('chase','sum'),
swing =('swing','sum'),
home_run =('home_run','sum'),
bip=('in_play','sum'),
pitch_count=('pitch_type', 'size'),
age=('age_bat','mean')
).reset_index()

xgrouped = fbb.groupby('game_year').agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
ev=('launch_speed','mean'),
la=('launch_angle','mean'),
count=('pitch_type','size')).reset_index()
xgrouped = xgrouped.fillna(0)
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped = xgrouped[['game_year','xwobacon','max_ev','ev','la']]
lg_avg = lg_avg.merge(xgrouped,on='game_year')

lg_avg['gb/fb'] = (lg_avg['ground_ball']/lg_avg['fly_ball'])
avg_rates = lg_avg[['game_year','xwobacon','la','ev','max_ev','gb/fb',
                 'pitch_count','bip','swing']]
avg_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
avg_rates['whiff'] = round(lg_avg['whiff']/lg_avg['swing'],3)*100
avg_rates['hh'] = round(lg_avg['hh']/lg_avg['bip'],3)*100
avg_rates['ld'] = round((lg_avg['line_drive'])/lg_avg['bip'],3)*100
avg_rates['hr'] = round((lg_avg['home_run'])/lg_avg['bip'],3)*100
avg_rates['barrel'] = round((lg_avg['barrels'])/lg_avg['bip'],3)*100
avg_rates['weak'] = round((lg_avg['poorly_hit'])/lg_avg['bip'],3)*100
avg_rates['swing%'] = round((lg_avg['swing'])/lg_avg['pitch_count'],3)*100
avg_rates['chase%'] = round((lg_avg['chase'])/lg_avg['swing'],3)*100


# every time we divide by avg_rates, that makes the new average 1  

loop_progress = 0
final_results = pd.DataFrame()

pa_count = [10,25,50,75,100,150,200,0]
for loop in range(len(pa_count)):
    pa_two = pa_count[loop]
    for u in range(len(pa_count)):
        pa_p = pa_count[u]
        for q in range(len(pa_count)):
            if pa_two == 0 or pa_p == 0:
                continue
            loop_progress += 1
            pa_c = pa_count[q]
            test = final_results.query('two_years_bbe == @ pa_two and prior_bbe == @pa_p and pre_split_bbe == @pa_c')
            if not test.empty:
                continue
            else:
                pass
            pa_c = pa_count[q] + 200
# these 3 nested for loops will allow us to get every combination of BBE total for three seasons
            newg = pd.DataFrame()
            years = list(grouped.game_year.unique())
            years.sort(reverse=True)
# gets all data for players who meet the qualifications
            for y in range(len(years)-2):
                c_year = years[y]
                current = grouped.query('bip >= @pa_c and game_year == @c_year').reset_index(drop=True)
                p_year = years[y+1]
                past = grouped.query('bip >= @pa_p and game_year == @p_year').reset_index(drop=True)
                current = current.append(past)
                p2_year = years[y+2]
                past_2 = grouped.query('bip >= @pa_two and game_year == @p2_year').reset_index(drop=True)
                current = current.append(past_2)
                names = current['playerid'].value_counts().reset_index().query('playerid == 3')
                data = grouped[grouped['playerid'].isin(names['index']) & grouped['game_year'].isin(current['game_year'].unique())]
                newg = newg.append(data)
# turns those cumulative stats into rates
            newg = newg.drop_duplicates(subset=['player_name','playerid','game_year'])
            newg = newg.sort_values(by=['playerid','game_year'],ascending=True).reset_index(drop=True)
            newg['gb/fb'] = round(newg['ground_ball']/newg['fly_ball'],2)
            rates2 = newg[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb',
                             'pitch_count','bip','swing']]
            rates2[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
            rates2['whiff'] = round(newg['whiff']/newg['swing'],3)*100
            rates2['hh'] = round(newg['hh']/newg['bip'],3)*100
            rates2['ld'] = round((newg['line_drive'])/newg['bip'],3)*100
            rates2['hr'] = round((newg['home_run'])/newg['bip'],3)*100
            rates2['barrel'] = round((newg['barrels'])/newg['bip'],3)*100
            rates2['weak'] = round((newg['poorly_hit'])/newg['bip'],3)*100
            rates2['swing%'] = round((newg['swing'])/newg['pitch_count'],3)*100
            rates2['chase%'] = round((newg['chase'])/newg['swing'],3)*100
            rates2 = rates2.drop(columns=['pitch_count','swing']).reset_index(drop=True)
            rates2 = rates2.sort_values(by=['playerid','game_year'],ascending=True).reset_index(drop=True)
            past_data = pd.DataFrame()
# this for loop does 3 things
            for z in range(len(rates2)-2):
            # checks that the players being evaluated are the same
                name = rates2.playerid[z]
                year_2 = rates2.game_year[z]
                year = rates2.game_year[z+1]
                name_2 = rates2.playerid[z+1]
                name_3 = rates2.playerid[z+2]
                if name == name_2 == name_3:
                    bbe_test = rates2.bip[z+2]
                    if bbe_test < pa_c:
                        continue
                    else:
                        pass
                else:
                    continue
            # if both true, takes their data and grabs random bbe from both "prior" years
                data_2 = batters.query('playerid == @name and game_year == @year_2').reset_index(drop=True)
                data_2['years_ago'] = 2
                data_1 = batters.query('playerid == @name and game_year == @year').reset_index(drop=True)
                data_1['years_ago'] = 1
                if sum(data_2.in_play) < pa_two or sum(data_1.in_play) < pa_p:
                    continue
                else:
                    pass
                for data in [data_2,data_1]:
                    if data.years_ago[0] == 1:
                        samp = pa_p
                    else:
                        samp = pa_two
                    if samp == 0:
                        continue
                    else:
                        pass
                    if sum(data.in_play) == samp:
                        past_data = past_data.append(data)
                        continue
                    data_index = np.arange(len(data))
                    np.random.shuffle(data_index)
            # average pitches per bbe is 5.73
                    total = ceil(5.7*samp)
                    select_rows = data_index[:total]
                    subset = data.iloc[select_rows].copy().reset_index(drop=True)
                    add_on = 2
                    while sum(subset.in_play) != samp:
                        if sum(subset.in_play) > samp:
                            subset = subset.iloc[:-1]
                        elif sum(subset.in_play) < samp:
                            subset = subset.append(data.iloc[data_index[total+(add_on-1):total+add_on]])
                            add_on += 1
                    past_data = past_data.append(subset)
            past_data = past_data.reset_index(drop=True)
            past_data = past_data.drop_duplicates()
            
# since we grabbed the raw pitches, need to transform into rates again
            
            fbb = past_data.query('in_play ==1')
            fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
            past_grouped = past_data.groupby(['player_name','playerid', 'game_year','years_ago']).agg(
            hh=('hh', 'sum'),
            barrels =('barrel','sum'),
            poorly_hit=('weak','sum'),
            fly_ball =('fly_ball','sum'),
            ground_ball =('ground_ball','sum'),
            line_drive =('line_drive','sum'),
            whiff =('whiff','sum'),
            chase=('chase','sum'),
            swing =('swing','sum'),
            home_run =('home_run','sum'),
            bip=('in_play','sum'),
            pitch_count=('pitch_type', 'size'),
            age=('age_bat','mean')
            ).reset_index()   
            xgrouped = fbb.groupby(['player_name','playerid', 'game_year','years_ago']).agg(
            tot_wob =('estimated_woba_using_speedangle','sum'),
            max_ev=('launch_speed','max'),
            count=('player_name','size')).reset_index()
            xgrouped['xwobacon'] = round(xgrouped['tot_wob'].astype(float)/xgrouped['count'],3)
            xgrouped = xgrouped[['player_name','playerid','game_year','years_ago','xwobacon','max_ev']]
            past_grouped = past_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year','years_ago'])
            past_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(past_grouped.set_index(['player_name','playerid', 'game_year']).index).values
            past_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']] = past_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']].astype(int)
            past_grouped['gb/fb'] = round(past_grouped['ground_ball']/past_grouped['fly_ball'],2)
            past_rates = past_grouped[['player_name','playerid','game_year','years_ago','xwobacon','la','ev','max_ev','gb/fb',
                             'pitch_count','bip','swing']]
            past_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0  
            past_rates['whiff'] = round(past_grouped['whiff']/past_grouped['swing'],3)*100
            past_rates['hh'] = round(past_grouped['hh']/past_grouped['bip'],3)*100
            past_rates['ld'] = round((past_grouped['line_drive'])/past_grouped['bip'],3)*100
            past_rates['hr'] = round((past_grouped['home_run'])/past_grouped['bip'],3)*100
            past_rates['barrel'] = round((past_grouped['barrels'])/past_grouped['bip'],3)*100
            past_rates['weak'] = round((past_grouped['poorly_hit'])/past_grouped['bip'],3)*100
            past_rates['swing%'] = round((past_grouped['swing'])/past_grouped['pitch_count'],3)*100
            past_rates['chase%'] = round((past_grouped['chase'])/past_grouped['swing'],3)*100
            past_rates = past_rates.drop(columns=['pitch_count','swing'])
            
            past_rates = past_rates.drop(columns='bip')
            for i in range(len(past_rates)):
                year = past_rates.game_year[i]
                subset = avg_rates.query('game_year == @year').drop(columns=['swing','pitch_count','bip'])
                past_rates.iloc[i,4:] = past_rates.iloc[i,4:]/subset.iloc[:,1:]
                past_rates.iloc[i,4:] = past_rates.iloc[i,4:].astype(float)
            
            
# similar process with current year data, less tricky b/c no random sample needed
            first_x = pd.DataFrame()
            after_200 = pd.DataFrame()
            names = list(rates2.playerid.unique())

            for x in range(len(names)):
                    name = names[x]
                    subset = rates2.query('playerid == @name').reset_index(drop=True)
                    for y in range(2,len(subset)):
                        bip = subset.bip[y]
                        bip_p = subset.bip[y-1]
                        bip_t = subset.bip[y-2]
                        if bip >= pa_c and bip_p >= pa_p and bip_t >= pa_two:
                            if pa_c > 200:
                                year = subset.game_year[y]
                                check = batters.query('playerid == @name and game_year == @year')
                                check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
                                row = (check['in_play'].cumsum() == (pa_c-200)).idxmax()+1
                                prior = check.iloc[:row]
                                post = check.iloc[row:]
                                first_x = first_x.append(prior)
                                after_200 = after_200.append(post)
                            else:
                                year = subset.game_year[y]
                                check = batters.query('playerid == @name and game_year == @year')
                                check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
                                row = (check['in_play'].cumsum() == (200)).idxmax()+1
                                post = check.iloc[row:]
                                after_200 = after_200.append(post)
                        else:
                            continue
            if not first_x.empty:
                fbb = first_x.query('in_play ==1')
                fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
                first_grouped = first_x.groupby(['player_name','playerid', 'game_year']).agg(
                hh=('hh', 'sum'), # Count of batted balls with exit velocity over 95 mph
                barrels =('barrel','sum'),
                poorly_hit=('weak','sum'),
                fly_ball =('fly_ball','sum'),
                ground_ball =('ground_ball','sum'),
                line_drive =('line_drive','sum'),
                whiff =('whiff','sum'),
                chase=('chase','sum'),
                swing =('swing','sum'),
                home_run =('home_run','sum'),
                bip=('in_play','sum'),
                pitch_count=('pitch_type', 'size'),
                age=('age_bat','mean')
                ).reset_index()
                
                first_grouped = first_grouped.query('ground_ball != 0 and fly_ball != 0').reset_index(drop=True)
                
                xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
                tot_wob =('estimated_woba_using_speedangle','sum'),
                max_ev=('launch_speed','max'),
                count=('player_name','size')).reset_index()
                xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
                xgrouped = xgrouped[['player_name','playerid','game_year','xwobacon','max_ev']]
                first_grouped = first_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])
                first_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(first_grouped.set_index(['player_name','playerid', 'game_year']).index).values
                
                first_grouped['gb/fb'] = round(first_grouped['ground_ball']/first_grouped['fly_ball'],2)
                first_rates = first_grouped[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb',
                                 'pitch_count','bip','swing']]
                first_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
                first_rates['whiff'] = round(first_grouped['whiff']/first_grouped['swing'],3)*100
                first_rates['hh'] = round(first_grouped['hh']/first_grouped['bip'],3)*100
                first_rates['ld'] = round((first_grouped['line_drive'])/first_grouped['bip'],3)*100
                first_rates['hr'] = round((first_grouped['home_run'])/first_grouped['bip'],3)*100
                first_rates['barrel'] = round((first_grouped['barrels'])/first_grouped['bip'],3)*100
                first_rates['weak'] = round((first_grouped['poorly_hit'])/first_grouped['bip'],3)*100
                first_rates['swing%'] = round((first_grouped['swing'])/first_grouped['pitch_count'],3)*100
                first_rates['chase%'] = round((first_grouped['chase'])/first_grouped['swing'],3)*100
                first_rates = first_rates.drop(columns=['pitch_count','swing','bip'])
                for i in range(len(first_rates)):
                    year = first_rates.game_year[i]
                    subset = avg_rates.query('game_year == @year').drop(columns=['swing','pitch_count','bip'])
                    first_rates.iloc[i,3:] = first_rates.iloc[i,3:]/subset.iloc[:,1:]
                    first_rates.iloc[i,3:] = first_rates.iloc[i,3:].astype(float)
            else:
                pass
            
                
            fbb = after_200.query('in_play ==1')
            fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
            after_grouped = after_200.groupby(['player_name','playerid', 'game_year']).agg(
            hh=('hh', 'sum'),
            barrels =('barrel','sum'),
            poorly_hit=('weak','sum'),
            fly_ball =('fly_ball','sum'),
            ground_ball =('ground_ball','sum'),
            line_drive =('line_drive','sum'),
            whiff =('whiff','sum'),
            chase=('chase','sum'),
            swing =('swing','sum'),
            home_run =('home_run','sum'),
            bip=('in_play','sum'),
            pitch_count=('pitch_type', 'size'),
            age=('age_bat','mean')
            ).reset_index()
            
            after_grouped = after_grouped[after_grouped['playerid'].isin(first_grouped['playerid'])].reset_index(drop=True)
            xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
            tot_wob =('estimated_woba_using_speedangle','sum'),
            max_ev=('launch_speed','max'),
            count=('player_name','size')).reset_index()
            xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
            xgrouped = xgrouped[['player_name','playerid','game_year','xwobacon','max_ev']]
            after_grouped = after_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])
            after_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(after_grouped.set_index(['player_name','playerid', 'game_year']).index).values

            after_grouped['gb/fb'] = round(after_grouped['ground_ball']/after_grouped['fly_ball'],2)
            after_rates = after_grouped[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb',
                             'pitch_count','bip','swing']]
            after_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
            after_rates['whiff'] = round(after_grouped['whiff']/after_grouped['swing'],3)*100
            after_rates['hh'] = round(after_grouped['hh']/after_grouped['bip'],3)*100
            after_rates['ld'] = round((after_grouped['line_drive'])/after_grouped['bip'],3)*100
            after_rates['hr'] = round((after_grouped['home_run'])/after_grouped['bip'],3)*100
            after_rates['barrel'] = round((after_grouped['barrels'])/after_grouped['bip'],3)*100
            after_rates['weak'] = round((after_grouped['poorly_hit'])/after_grouped['bip'],3)*100
            after_rates['swing%'] = round((after_grouped['swing'])/after_grouped['pitch_count'],3)*100
            after_rates['chase%'] = round((after_grouped['chase'])/after_grouped['swing'],3)*100
            after_rates = after_rates.drop(columns=['pitch_count','swing'])
            after_rates = after_rates.drop(columns='bip')
            
            for i in range(len(after_rates)):
                year = after_rates.game_year[i]
                subset = avg_rates.query('game_year == @year').drop(columns=['swing','pitch_count','bip'])
                after_rates.iloc[i,3:] = after_rates.iloc[i,3:]/subset.iloc[:,1:]
                after_rates.iloc[i,3:] = after_rates.iloc[i,3:].astype(float)
            
            for i in range(3,after_rates.shape[1]):
                if first_x.empty:
                    column = after_rates.columns[i]
                    merge = after_rates[['player_name','playerid','game_year',column]].sort_values(by=['playerid','game_year'],ascending=False).reset_index(drop=True)
                    column_b = column+'_x'
                    column_a = column+'_y'
                    column_c = column+'_2'
                else:
                    column = past_rates.columns[i+1]
                    first = first_rates[['player_name','playerid','game_year',column]]
                    after = after_rates[['player_name','playerid','game_year',column]]
                    merge = first.merge(after,how='inner',on=['playerid','game_year']).sort_values(by=['playerid','game_year'],ascending=False).reset_index(drop=True)
                    column_b = column+'_x'
                    column_a = column+'_y'
                    column_c = column+'_2'
                for z in range(len(merge)):
                    year1 = (merge.game_year[z])-1
                    year2 = (merge.game_year[z])-2
                    name = merge.playerid[z]
                    data = past_rates.query('playerid == @name and ((game_year == @year1 and years_ago == 1) or (game_year == @year2 and years_ago == 2))')[['player_name','playerid','game_year',column]]
                    if z == 0:
                        past = data
                    else:
                        past = past.append(data)
                past = past.sort_values(by=['playerid','game_year'],ascending=False).reset_index(drop=True)
                evens = past.iloc[::2].reset_index(drop=True)
                odds = past.iloc[1::2].reset_index(drop=True)
                evens[f'{column_c}'] = odds[column]
                evens.game_year = evens.game_year + 1
                merge = merge.merge(evens,how='inner',on=['playerid','game_year']).sort_values(by=['playerid','game_year'],ascending=False).reset_index(drop=True)
                gb_check = merge[merge.isin([inf,nan]).any(axis=1)]
                if gb_check.empty:
                    pass
                else:
                    merge = merge.drop(gb_check.index).reset_index(drop=True)
                if not first_x.empty:
                    def objective(weights):
                        predictions = weights[0] * merge[column_b] + weights[1] * merge[column] + weights[2] * merge[column_c] + weights[3] * 1
                        return sqrt(mean_squared_error(predictions, merge[column_a]))
                    
                    result = minimize(objective, x0=[0.25, 0.25, 0.25, 0.25], 
                                      bounds=[(0, 1), (0, 1), (0, 1), (0, 1) ],
                                      constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1})
                    
                    best_weights = result.x.round(3)
                    if i == 3:
                        results = pd.DataFrame([[column,best_weights[0],best_weights[1],best_weights[2],best_weights[3],round(result.fun,2)]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])
                    else:
                        results = pd.concat([results,pd.DataFrame([[column,best_weights[0],best_weights[1],best_weights[2],best_weights[3],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])],ignore_index=True)
            
                else:
                    def objective(weights):
                        predictions = weights[0] * merge[column_a] + weights[1] * merge[column_c] + weights[2] * 1
                        return sqrt(mean_squared_error(predictions, merge[column_b]))
                    
                    result = minimize(objective, x0=[0.33, 0.33, 0.34], 
                                      bounds=[(0, 1), (0, 1), (0, 1)],
                                      constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1})
                    
                    best_weights = result.x.round(3)
                    if i == 3:
                        results = pd.DataFrame([[column,0,best_weights[0],best_weights[1],best_weights[2],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])
                    else:
                        results = pd.concat([results,pd.DataFrame([[column,0,best_weights[0],best_weights[1],best_weights[2],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])],ignore_index=True)
            results[['pre_split_bbe','prior_bbe','two_years_bbe','data_points']] = (pa_c)-200,pa_p,pa_two,len(merge)
            final_results = final_results.append(results)
            final_results.to_csv('bbe_weights.csv',index=False)

final_results = final_results.sort_values(by=['two_years_bbe','prior_bbe','pre_split_bbe']).reset_index(drop=True)
            
# pre-2021 data is no longer necessary - remove for speed
batters = batters.query('game_year > 2020')
batters.to_csv('batters.csv',index=False)
#%% same thing but for pitchers
import pandas as pd
from statistics import mean
from numpy import sqrt
import numpy as np
from math import ceil
from scipy.optimize import minimize
from numpy import nan, inf
from sklearn.metrics import mean_squared_error
from math import sqrt 
from random import randint
pitchers = pd.read_csv('pitchers.csv')
pitchers_2 = pd.read_csv('pitchers15.csv')
pitchers=pitchers.append(pitchers_2)
fbb = pitchers.query('in_play==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
grouped = pitchers.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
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
    x_move =('pfx_x','mean'),
    z_move =('pfx_z','mean'),
    extension =('release_extension','mean'),
    home_run =('home_run','sum'),
    pitch_count=('pitch_type','size')).reset_index()
xgrouped = fbb.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
ev=('launch_speed','mean'),
la=('launch_angle','mean'),
count=('pitch_type','size')).reset_index()
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','xwobacon','ev','la']]
grouped = grouped.merge(xgrouped,on=['player_name','playerid','game_year','pitch_type'])
#grouped = grouped.dropna(subset=['velo','spin_rate'])
grouped = grouped.round({'spin_rate': 0, 'velo': 1})
grouped = grouped.query('fly_ball != 0 and ground_ball != 0')
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
grouped = grouped.query('bip >= 10')
list(grouped.pitch_type.unique())
# pitch averages
lg_avg = pitchers.groupby('pitch_type').agg(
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
    x_move =('pfx_x','mean'),
    z_move =('pfx_z','mean'),
    extension =('release_extension','mean'),
    home_run =('home_run','sum'),
    pitch_count=('pitch_type','size')).reset_index()
lg_avg = lg_avg.query('bip > 20')
xgrouped = fbb.groupby('pitch_type').agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
ev=('launch_speed','mean'),
la=('launch_angle','mean'),
count=('pitch_type','size')).reset_index().query('count > 20')
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped = xgrouped[['pitch_type','xwobacon','ev','la']]
lg_avg = lg_avg.merge(xgrouped,on=['pitch_type'])
#grouped = grouped.dropna(subset=['velo','spin_rate'])
lg_avg = lg_avg.round({'spin_rate': 0, 'velo': 1})
lg_avg = lg_avg.query('fly_ball != 0 and ground_ball != 0')
lg_avg['gb/fb'] = (lg_avg['ground_ball']/lg_avg['fly_ball'])

pitch_rates = lg_avg[['pitch_type','xwobacon',
             'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
pitch_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
#split_metrics[[averages.columns[[range(2,len(averages.columns))]]]] = 0
pitch_rates['whiff'] = round(lg_avg['whiff']/lg_avg['swing'],3)*100
pitch_rates['hh'] = round(lg_avg['hh']/lg_avg['bip'],3)*100
pitch_rates['ld'] = round((lg_avg['line_drive'])/lg_avg['bip'],3)*100
pitch_rates['hr'] = round((lg_avg['home_run'])/lg_avg['bip'],3)*100
pitch_rates['barrel'] = round((lg_avg['barrels'])/lg_avg['bip'],3)*100
pitch_rates['weak'] = round((lg_avg['poorly_hit'])/lg_avg['bip'],3)*100
pitch_rates['swing%'] = round((lg_avg['swing'])/lg_avg['pitch_count'],3)*100
pitch_rates['chase%'] = round((lg_avg['chase'])/lg_avg['swing'],3)*100

# using league average hr
pitch_rates.hr = round(sum(lg_avg.home_run)/sum(lg_avg.bip),3)*100
loop_progress = 0
final_results = pd.read_csv('bbe_weights_pitchers.csv')
pa_count = [10,25,50,75,100,0] #smaller samples for sample size concerns
for loop in range(len(pa_count)):
    pa_two = pa_count[loop]
    for u in range(len(pa_count)):
        pa_p = pa_count[u]
        for q in range(len(pa_count)):
            if pa_two == 0 or pa_p == 0:
                continue
            loop_progress += 1
# these 3 nested for loops will allow us to get every combination of BBE total for three seasons
            pa_c = pa_count[q]
            test = final_results.query('two_years_bbe == @ pa_two and prior_bbe == @pa_p and pre_split_bbe == @pa_c')
            if test.empty:
                pass
            else:
                continue
            pa_c = pa_count[q] + 100
            newg = pd.DataFrame()
            years = list(grouped.game_year.unique())
            years.sort(reverse=True)
# gets all data for players who meet the qualifications
            for y in range(len(years)-2):
                c_year = years[y]
                current = grouped.query('bip >= @pa_c and game_year == @c_year').reset_index(drop=True)
                p_year = years[y+1]
                past = grouped.query('bip >= @pa_p and game_year == @p_year').reset_index(drop=True)
                current = current.append(past)
                p2_year = years[y+2]
                past_2 = grouped.query('bip >= @pa_two and game_year == @p2_year').reset_index(drop=True)
                current = current.append(past_2)
                names = current[['playerid','pitch_type']].value_counts().reset_index().rename(columns={0:'id_check'}).query('id_check == 3')
                data = grouped[grouped['playerid'].isin(names['playerid']) & grouped['game_year'].isin(current['game_year'].unique())]
                newg = newg.append(data)
# turns those cumulative stats into rates
            newg = newg.drop_duplicates(subset=['player_name','playerid','game_year','pitch_type'])
            newg = newg.sort_values(by=['playerid','pitch_type','game_year'],ascending=True).reset_index(drop=True)
            newg['gb/fb'] = round(newg['ground_ball']/newg['fly_ball'],2)
            rates2 = newg[['player_name','playerid','game_year','pitch_type','xwobacon',
                 'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
            rates2[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
            rates2['whiff'] = round(newg['whiff']/newg['swing'],3)*100
            rates2['hh'] = round(newg['hh']/newg['bip'],3)*100
            rates2['ld'] = round((newg['line_drive'])/newg['bip'],3)*100
            rates2['hr'] = round((newg['home_run'])/newg['bip'],3)*100
            rates2['barrel'] = round((newg['barrels'])/newg['bip'],3)*100
            rates2['weak'] = round((newg['poorly_hit'])/newg['bip'],3)*100
            rates2['swing%'] = round((newg['swing'])/newg['pitch_count'],3)*100
            rates2['chase%'] = round((newg['chase'])/newg['swing'],3)*100
            rates2 = rates2.drop(columns=['pitch_count','swing']).reset_index(drop=True)
            rates2 = rates2.sort_values(by=['playerid','pitch_type','game_year'],ascending=True).reset_index(drop=True)
            past_data = pd.DataFrame()
# this for loop does 3 things
            for z in range(len(rates2)-2):
            # checks that the players being evaluated are the same
                pitch_1 = rates2.pitch_type[z]
                pitch_2 = rates2.pitch_type[z+1]
                pitch_3 = rates2.pitch_type[z+2]
                name = rates2.playerid[z]
                last_year = rates2.game_year[z+2]
                year_2 = rates2.game_year[z]
                year = rates2.game_year[z+1]
                name_2 = rates2.playerid[z+1]
                name_3 = rates2.playerid[z+2]
                if name == name_2 == name_3 and (last_year - year_2) == 2 and pitch_1 == pitch_2 == pitch_3:
                    bbe_test = rates2.bip[z+2]
                    if bbe_test < pa_c:
                        continue
                    else:
                        pass
                else:
                    continue
            # if both true, takes their data and grabs random bbe from both "prior" years
                data_2 = pitchers.query('playerid == @name and game_year == @year_2 and pitch_type == @pitch_1').reset_index(drop=True)
                data_2['years_ago'] = 2
                data_1 = pitchers.query('playerid == @name and game_year == @year and pitch_type == @pitch_2').reset_index(drop=True)
                data_1['years_ago'] = 1
                if sum(data_2.in_play) < pa_two or sum(data_1.in_play) < pa_p:
                    continue
                else:
                    pass
                for data in [data_2,data_1]:
                    if data.years_ago[0] == 1:
                        samp = pa_p
                    else:
                        samp = pa_two
                    if samp == 0:
                        continue
                    else:
                        pass
                    if sum(data.in_play) == samp:
                        past_data = past_data.append(data)
                        continue
                    else:
                        pass
                    data_index = np.arange(len(data))
                    np.random.shuffle(data_index)
            # average pitches per bbe is 5.73
                    total = ceil(5.7*samp)
                    select_rows = data_index[:total]
                    subset = data.iloc[select_rows].copy().reset_index(drop=True)
                    add_on = 2
                    while sum(subset.in_play) != samp:
                        if sum(subset.in_play) > samp:
                            subset = subset.iloc[:-1]
                        elif sum(subset.in_play) < samp:
                            subset = subset.append(data.iloc[data_index[total+(add_on-1):total+add_on]])
                            add_on += 1
                    subset = subset.reset_index(drop=True)
                    if sum(subset.ground_ball) == 0:
                        subset = subset.drop(randint(0,len(subset)-1)).reset_index(drop=True)
                        gbd = data.query('ground_ball == 1').reset_index(drop=True)
                        row = randint(0,len(gbd)-1)
                        subset = subset.append(data.iloc[row]).reset_index(drop=True)
                    elif sum(subset.fly_ball) == 0:
                        subset = subset.drop(randint(0,len(subset)-1)).reset_index(drop=True)
                        gbd = data.query('fly_ball == 1').reset_index(drop=True)
                        row = randint(0,len(gbd)-1)
                        subset = subset.append(data.iloc[row]).reset_index(drop=True)
                    past_data = past_data.append(subset)
            past_data = past_data.reset_index(drop=True)
            past_data = past_data.drop_duplicates()
            
# since we grabbed the raw pitches, need to transform into rates again
            
            fbb = past_data.query('in_play ==1')
            fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
            past_grouped = past_data.groupby(['player_name','playerid', 'game_year', 'pitch_type','years_ago']).agg(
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
            x_move =('pfx_x','mean'),
            z_move =('pfx_z','mean'),
            extension =('release_extension','mean'),
            home_run =('home_run','sum'),
            pitch_count=('pitch_type','size')).reset_index()
            xgrouped = fbb.groupby(['player_name','playerid', 'game_year','pitch_type','years_ago']).agg(
            tot_wob =('estimated_woba_using_speedangle','sum'),
            max_ev=('launch_speed','max'),
            count=('player_name','size')).reset_index()
            xgrouped['xwobacon'] = round(xgrouped['tot_wob'].astype(float)/xgrouped['count'],3)
            xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','years_ago','xwobacon','max_ev']]
            past_grouped = past_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year','pitch_type','years_ago'])
            past_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid','pitch_type','years_ago', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(past_grouped.set_index(['player_name','playerid','pitch_type','years_ago','game_year']).index).values
            past_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']] = past_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']].astype(int)
            past_grouped['gb/fb'] = round(past_grouped['ground_ball']/past_grouped['fly_ball'],2)
            
            
            past_rates = past_grouped[['player_name','playerid','game_year','pitch_type','years_ago','xwobacon',
                 'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
            past_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
            past_rates['whiff'] = round(past_grouped['whiff']/past_grouped['swing'],3)*100
            past_rates['hh'] = round(past_grouped['hh']/past_grouped['bip'],3)*100
            past_rates['ld'] = round((past_grouped['line_drive'])/past_grouped['bip'],3)*100
            past_rates['hr'] = round((past_grouped['home_run'])/past_grouped['bip'],3)*100
            past_rates['barrel'] = round((past_grouped['barrels'])/past_grouped['bip'],3)*100
            past_rates['weak'] = round((past_grouped['poorly_hit'])/past_grouped['bip'],3)*100
            past_rates['swing%'] = round((past_grouped['swing'])/past_grouped['pitch_count'],3)*100
            past_rates['chase%'] = round((past_grouped['chase'])/past_grouped['swing'],3)*100
            past_rates = past_rates.drop(columns=['pitch_count','swing'])
            past_rates = past_rates.sort_values(by=['playerid','pitch_type','game_year'],ascending=True).reset_index(drop=True)
            
            past_rates = past_rates.drop(columns='bip')
            for i in range(len(past_rates)):
                pitch = past_rates.pitch_type[i]
                subset = pitch_rates.query('pitch_type == @pitch').drop(columns=['swing','pitch_count','bip'])
                past_rates.iloc[i,5:] = past_rates.iloc[i,5:]/subset.iloc[:,1:]
                past_rates.iloc[i,5:] = past_rates.iloc[i,5:].astype(float)
            
# similar process with current year data, less tricky b/c no random sample needed
            first_x = pd.DataFrame()
            after_100 = pd.DataFrame()
            names = past_rates[['player_name','playerid','pitch_type']].drop_duplicates().reset_index(drop=True)

            for x in range(len(names)):
                    name = names.playerid[x]
                    pitch = names.pitch_type[x]
                    subset = rates2.query('playerid == @name and pitch_type == @pitch').reset_index(drop=True)
                    if len(subset) < 3:
                        continue
                    for y in range(2,len(subset)):
                        bip = subset.bip[y]
                        bip_p = subset.bip[y-1]
                        bip_t = subset.bip[y-2]
                        year_2 = subset.game_year[y]
                        year_0 = subset.game_year[y-2]
                        if (year_2 - year_0) > 2:
                            continue
                        if bip >= pa_c and bip_p >= pa_p and bip_t >= pa_two:
                            if pa_c > 100:
                                year = subset.game_year[y]
                                check = pitchers.query('playerid == @name and game_year == @year and pitch_type == @pitch')
                                check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
                                row = (check['in_play'].cumsum() == (pa_c-100)).idxmax()+1
                                prior = check.iloc[:row]                                
                                post = check.iloc[row:]
                                first_x = first_x.append(prior)
                                after_100 = after_100.append(post)
                            else:
                                year = subset.game_year[y]
                                check = pitchers.query('playerid == @name and game_year == @year and pitch_type == @pitch')
                                check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
                                row = (check['in_play'].cumsum() == (100)).idxmax()+1
                                post = check.iloc[row:]
                                after_100 = after_100.append(post)
                        else:
                            continue
            if not first_x.empty:
                fbb = first_x.query('in_play ==1')
                fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
                first_grouped = first_x.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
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
                x_move =('pfx_x','mean'),
                z_move =('pfx_z','mean'),
                extension =('release_extension','mean'),
                home_run =('home_run','sum'),
                pitch_count=('pitch_type','size')).reset_index()
                xgrouped = fbb.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
                tot_wob =('estimated_woba_using_speedangle','sum'),
                max_ev=('launch_speed','max'),
                count=('player_name','size')).reset_index()
                xgrouped['xwobacon'] = round(xgrouped['tot_wob'].astype(float)/xgrouped['count'],3)
                xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','xwobacon','max_ev']]
                first_grouped = first_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year','pitch_type'])
                first_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid','pitch_type', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(first_grouped.set_index(['player_name','playerid','pitch_type','game_year']).index).values
                first_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']] = first_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']].astype(int)
                first_grouped['gb/fb'] = round(first_grouped['ground_ball']/first_grouped['fly_ball'],2)
                
                
                first_rates = first_grouped[['player_name','playerid','game_year','pitch_type','xwobacon',
                     'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
                first_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
                first_rates['whiff'] = round(first_grouped['whiff']/first_grouped['swing'],3)*100
                first_rates['hh'] = round(first_grouped['hh']/first_grouped['bip'],3)*100
                first_rates['ld'] = round((first_grouped['line_drive'])/first_grouped['bip'],3)*100
                first_rates['hr'] = round((first_grouped['home_run'])/first_grouped['bip'],3)*100
                first_rates['barrel'] = round((first_grouped['barrels'])/first_grouped['bip'],3)*100
                first_rates['weak'] = round((first_grouped['poorly_hit'])/first_grouped['bip'],3)*100
                first_rates['swing%'] = round((first_grouped['swing'])/first_grouped['pitch_count'],3)*100
                first_rates['chase%'] = round((first_grouped['chase'])/first_grouped['swing'],3)*100
                first_rates = first_rates.drop(columns=['pitch_count','swing','bip'])
                first_rates = first_rates.sort_values(by=['playerid','pitch_type','game_year'],ascending=True).reset_index(drop=True)
                
                for i in range(len(first_rates)):
                    pitch = past_rates.pitch_type[i]
                    subset = pitch_rates.query('pitch_type == @pitch').drop(columns=['swing','pitch_count','bip'])
                    first_rates.iloc[i,4:] = first_rates.iloc[i,4:]/subset.iloc[:,1:]
                    first_rates.iloc[i,4:] = first_rates.iloc[i,4:].astype(float)

            else:
                pass
            fbb = after_100.query('in_play ==1')
            fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
            after_grouped = after_100.groupby(['player_name','playerid', 'game_year', 'pitch_type']).agg(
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
            x_move =('pfx_x','mean'),
            z_move =('pfx_z','mean'),
            extension =('release_extension','mean'),
            home_run =('home_run','sum'),
            pitch_count=('pitch_type','size')).reset_index()
            xgrouped = fbb.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
            tot_wob =('estimated_woba_using_speedangle','sum'),
            max_ev=('launch_speed','max'),
            count=('player_name','size')).reset_index()
            xgrouped['xwobacon'] = round(xgrouped['tot_wob'].astype(float)/xgrouped['count'],3)
            xgrouped = xgrouped[['player_name','playerid','game_year','pitch_type','xwobacon','max_ev']]
            after_grouped = after_grouped.merge(xgrouped,on=['player_name','playerid', 'game_year','pitch_type'])
            after_grouped[['ev', 'la']] = fbb.groupby(['player_name','playerid','pitch_type', 'game_year'])[['launch_speed', 'launch_angle']].mean().round(1).reindex(after_grouped.set_index(['player_name','playerid','pitch_type','game_year']).index).values
            after_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']] = after_grouped[['hh','barrels','poorly_hit','fly_ball','ground_ball','line_drive','whiff','chase','swing','home_run','bip']].astype(int)
            after_grouped['gb/fb'] = round(after_grouped['ground_ball']/after_grouped['fly_ball'],2)
            
            
            after_rates = after_grouped[['player_name','playerid','game_year','pitch_type','xwobacon',
                 'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
            after_rates[['whiff','hh','ld','barrel','weak','hr','swing%','chase%']] = 0
            after_rates['whiff'] = round(after_grouped['whiff']/after_grouped['swing'],3)*100
            after_rates['hh'] = round(after_grouped['hh']/after_grouped['bip'],3)*100
            after_rates['ld'] = round((after_grouped['line_drive'])/after_grouped['bip'],3)*100
            after_rates['hr'] = round((after_grouped['home_run'])/after_grouped['bip'],3)*100
            after_rates['barrel'] = round((after_grouped['barrels'])/after_grouped['bip'],3)*100
            after_rates['weak'] = round((after_grouped['poorly_hit'])/after_grouped['bip'],3)*100
            after_rates['swing%'] = round((after_grouped['swing'])/after_grouped['pitch_count'],3)*100
            after_rates['chase%'] = round((after_grouped['chase'])/after_grouped['swing'],3)*100
            after_rates = after_rates.drop(columns=['pitch_count','swing'])
            after_rates = after_rates.sort_values(by=['playerid','pitch_type','game_year'],ascending=True).reset_index(drop=True)
            after_rates = after_rates.drop(columns='bip')
            
            for i in range(len(after_rates)):
                pitch = past_rates.pitch_type[i]
                subset = pitch_rates.query('pitch_type == @pitch').drop(columns=['swing','pitch_count','bip'])
                after_rates.iloc[i,4:] = after_rates.iloc[i,4:]/subset.iloc[:,1:]
                after_rates.iloc[i,4:] = after_rates.iloc[i,4:].astype(float)
            
            for i in range(4,after_rates.shape[1]):
                if first_x.empty:
                    column = after_rates.columns[i]
                    merge = after_rates[['player_name','playerid','game_year','pitch_type',column]].sort_values(by=['playerid','pitch_type','game_year'],ascending=False).reset_index(drop=True)
                    column_b = column+'_x'
                    column_a = column+'_y'
                    column_c = column+'_2'
                else:
                    column = past_rates.columns[i+1]
                    first = first_rates[['player_name','playerid','game_year','pitch_type',column]]
                    after = after_rates[['player_name','playerid','game_year','pitch_type',column]]
                    merge = first.merge(after,how='inner',on=['playerid','game_year','pitch_type']).sort_values(by=['playerid','game_year','pitch_type'],ascending=False).reset_index(drop=True)
                    column_b = column+'_x'
                    column_a = column+'_y'
                    column_c = column+'_2'
                for z in range(len(merge)):
                    year1 = (merge.game_year[z])-1
                    year2 = (merge.game_year[z])-2
                    name = merge.playerid[z]
                    pitch = merge.pitch_type[z]
                    data = past_rates.query('playerid == @name and ((game_year == @year1 and years_ago == 1) or (game_year == @year2 and years_ago == 2)) and pitch_type == @pitch')[['player_name','playerid','game_year','pitch_type',column]]
                    if z == 0:
                        past = data
                    else:
                        past = past.append(data)
                past = past.sort_values(by=['playerid','pitch_type','game_year'],ascending=False).reset_index(drop=True)
                evens = past.iloc[::2].reset_index(drop=True)
                odds = past.iloc[1::2].reset_index(drop=True)
                evens[f'{column_c}'] = odds[column]
                evens.game_year = evens.game_year + 1
                merge = merge.merge(evens,how='inner',on=['playerid','game_year','pitch_type']).sort_values(by=['playerid','game_year','pitch_type'],ascending=False).reset_index(drop=True)
                gb_check = merge[merge.isin([inf,nan]).any(axis=1)]
                if gb_check.empty:
                    pass
                else:
                    merge = merge.drop(gb_check.index).reset_index(drop=True)
                if not first_x.empty:
                    def objective(weights):
                        predictions = weights[0] * merge[column_b] + weights[1] * merge[column] + weights[2] * merge[column_c] + weights[3] * 1
                        return sqrt(mean_squared_error(predictions, merge[column_a]))
                    
                    result = minimize(objective, x0=[0.25, 0.25, 0.25, 0.25], 
                                      bounds=[(0, 1), (0, 1), (0, 1), (0, 1) ],
                                      constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1})
         
                    best_weights = result.x.round(3)
                    if i == 4:
                        results = pd.DataFrame([[column,best_weights[0],best_weights[1],best_weights[2],best_weights[3],round(result.fun,2)]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])
                    else:
                        results = pd.concat([results,pd.DataFrame([[column,best_weights[0],best_weights[1],best_weights[2],best_weights[3],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])],ignore_index=True)
            
                else:
                    def objective(weights):
                        predictions = weights[0] * merge[column_a] + weights[1] * merge[column_c] + weights[2] * 1
                        return sqrt(mean_squared_error(predictions, merge[column_b]))
                    
                    result = minimize(objective, x0=[0.33, 0.33, 0.34], 
                                      bounds=[(0, 1), (0, 1), (0, 1)],
                                      constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1})
                    
                    best_weights = result.x.round(3)
                    if i == 4:
                        results = pd.DataFrame([[column,0,best_weights[0],best_weights[1],best_weights[2],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])
                    else:
                        results = pd.concat([results,pd.DataFrame([[column,0,best_weights[0],best_weights[1],best_weights[2],round(result.fun,2) ]], columns=['stat', 'pre_split','prior_year','two_years','league_average','correlation'])],ignore_index=True)
            results[['pre_split_bbe','prior_bbe','two_years_bbe','data_points']] = (pa_c)-100,pa_p,pa_two,len(merge)
            final_results = final_results.append(results)
            final_results.to_csv('bbe_weights_pitchers.csv',index=False)
            
final_results = final_results.sort_values(by=['two_years_bbe','prior_bbe','pre_split_bbe']).reset_index(drop=True)
pitchers = pitchers.query('game_year > 2020')
pitchers.to_csv('pitchers.csv',index=False)
#%% Section 5: Finally we are onto creating the ratings
import pandas as pd
import pybaseball as bb
from modify_pitchers import modify_pitchers
from modify_batters import modify_batters
from unidecode import unidecode
import subprocess
import tempfile
import os
import pandas as pd
from io import StringIO
from pandas.errors import ParserError
matchups = pd.read_csv('all_odds_empty.csv')
matchups['month'] = pd.to_datetime(matchups['date']).dt.month
factors = pd.read_excel('HR_factors.xlsx') 
# Get batters
date = '2023-10-01'
batters = pd.read_csv('pitches_b.csv')
old_hits = pd.read_csv('old_hits.csv')
hit_stats = modify_batters(batters,old_hits,date)
# pitchers
old_pitch = pd.read_csv('old_pitch.csv')
pitchers = pd.read_csv('pitchers.csv')

pitch_stats = modify_pitchers(pitchers,old_pitch,date)

hit_stats.pred_hr = hit_stats.pred_hr.clip(lower=0.01)
pitch_stats.pred_hr = pitch_stats.pred_hr.clip(lower=0.01)

"""
date = matchups.date[0]
date = datetime.strptime(date,'%m/%d/%Y') + timedelta(days=7)
date = datetime.strftime(date,'%m/%d/%Y')
weekly = matchups.query('date <= @date').reset_index(drop=True)
"""
from statistics import mean
from scipy import stats
from math import floor,ceil
pa_mod = {0:0,1:0.44,2:1.21,3:1.36,4:1.50,5:1.5}
pa_per_game = {1: 4.65,2: 4.55,3: 4.43,4: 4.33,5: 4.24,6: 4.13,7: 4.01,8: 3.90,9: 3.77}
hr_by_month = {3:0.93,4:0.93,5:0.95,6:1.02,7:1.05,8:1.04,9:1.01}
final_ratings=pd.DataFrame()
week_pacer = 0
dates_list = list(matchups['date'].unique())
dates_list = dates_list[145:]
for date in dates_list:
    c_year = int(date[:4])
    daily = matchups.query('date == @date').reset_index(drop=True)
    if daily.empty:
        continue
    else:
        pass
    if date == '2024-04-01' or date == '2025-04-01' :
        hit_stats = modify_batters(batters,old_hits,date)
        pitch_stats = modify_pitchers(pitchers,old_pitch,date)
        hit_stats.pred_hr = hit_stats.pred_hr.clip(lower=0.01)
        pitch_stats.pred_hr = pitch_stats.pred_hr.clip(lower=0.01)         
    else:
        if week_pacer%7 == 0 and date != '2023-04-26':
            hit_stats = modify_batters(batters,old_hits,date)
            pitch_stats = modify_pitchers(pitchers,old_pitch,date)
            hit_stats.pred_hr = hit_stats.pred_hr.clip(lower=0.01)
            pitch_stats.pred_hr = pitch_stats.pred_hr.clip(lower=0.01)          
        else:
            pass
    week_pacer += 1
        
    r_code = f"""
    library(baseballr)
    team_ids <- c(108:121, 133:147, 158)
    all_rosters <- lapply(team_ids, function(x) {{ roster <- try(mlb_rosters(team_id = x, season = 2024, roster_type = 'active', date='{date}'), silent = TRUE); if(!inherits(roster, "try-error")) {{ roster$team_id <- x; roster }} }})
    combined_rosters <- do.call(rbind, all_rosters[!sapply(all_rosters, is.null)])
    write.csv(combined_rosters, stdout(), row.names = FALSE)
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.R', delete=False) as f:
        f.write(r_code)
        temp_script = f.name
    result = subprocess.run([r'C:\Program Files\R\R-4.2.1\bin\Rscript.exe', temp_script], 
                           capture_output=True, text=True, check=True, encoding='utf-8')
    os.unlink(temp_script)
    players = pd.read_csv(StringIO(result.stdout))
    players = players.applymap(lambda x: unidecode(str(x)) if pd.notna(x) else x)
    players = players.rename(columns={'person_id':'playerid'})
    players[['team_id','playerid']] = players[['team_id','playerid']].astype(int)
    team_merge = factors[['team_id','team']].drop_duplicates()
    players = players.merge(team_merge,how='left',on='team_id')
    players = players[['team_id','playerid','team']]
    
    pitch_daily = pitch_stats.merge(players,how='inner',on='playerid')
    hits_daily = hit_stats.merge(players,how='inner',on='playerid')
    teams = list(daily['team'].drop_duplicates())
    
    bullpen_stats = pd.DataFrame()
    for team in teams:
        scope = pitch_daily.query('team == @team')
        bf_values = sorted(scope.avg_bf.unique(), reverse=True)
        starter_line = bf_values[4]
        scope = scope.query('avg_bf < @starter_line') # drops highest 5 which is the rotation in many cases
        if scope.empty:
            scope = pitch_daily.query('team == @team')
            scope = scope.query('avg_bf < 9')
        pitch_list = list(scope.pitch_type.unique())
        team_bps = pd.DataFrame()
        for pitch in pitch_list:
            pbp = scope.query('pitch_type == @pitch')
            pbp = pbp.groupby('pitch_type').agg(
                pred_hr = ('pred_hr','mean'),
                pitch_count = ('pitch_count','sum')).reset_index().round(2)
            pbp['team'] = team
            team_bps = team_bps.append(pbp)
        team_bps = team_bps.reset_index(drop=True)
        total_count = team_bps['pitch_count'].sum()
        team_bps['percentage'] = (team_bps['pitch_count']/total_count).astype(float)
        bullpen_stats = bullpen_stats.append(team_bps)
    bullpen_stats = bullpen_stats.round(3)
    daily['rating'] = 0
    for i in range(len(daily)):
        b_name = daily.batterid[i]
        p_name = daily.pitcher[i]
        stadium = daily.home[i]
        pa_count=pa_per_game[daily['#'][i]]
        if daily.team[i] == daily.home[i]:
            opp_bp = daily.away[i]
        else:
            opp_bp = daily.home[i]
        bp = bullpen_stats.query('team == @opp_bp').reset_index(drop=True)
        bat = hit_stats.query('playerid == @b_name').reset_index(drop=True)
        pitch = pitch_stats.query('playerid == @p_name').reset_index(drop=True)
        if not bat.empty and not pitch.empty:
            matchup = bat.merge(pitch,how='outer',on='pitch_type').fillna(0)
            matchup['rating'] = 0
            matchup = matchup.sort_values(by='pred_hr_x',ascending = False)
            matchup = matchup.drop_duplicates(subset='pitch_type',keep='first').reset_index(drop=True)
            matchup['percentage'] = round(matchup.pitch_count/sum(matchup.pitch_count),3)
            for q in range(0,len(matchup)):
                bat_r = matchup['pred_hr_x'][q]
                pit_r = matchup['pred_hr_y'][q]
                amt = matchup['percentage'][q]
                if bat_r == 0:
                    real_pitches = matchup.query('pred_hr_x != 0')
                    matchup['rating'][q] = round((pit_r+(mean(real_pitches.pred_hr_x)*0.9))*amt,2)
                elif pit_r == 0:
                    continue
                else:
                    matchup['rating'][q] = round((pit_r++bat_r)*amt,2)
            rating = round(sum(matchup.rating),2)
        else: continue
        bf_mean = pitch.avg_bf[0]
        bf_std = pitch.std_bf[0]
        if bf_std != bf_std or bf_std == 0:
            bf_std = round(mean(pitch_stats.query('avg_bf >= 10.0')['std_bf'].dropna()),2)
        else:
            pass
        starter_pa = 0
        pa = 1
        starter_mod = 0
        spot = int(daily['#'][i])
        for p in range(spot,spot+37,9):
            zs1 = round((p-bf_mean)/bf_std,2)
            zs2 = round(((p+9)-bf_mean)/bf_std,2)        
            prob = round(stats.norm.cdf(zs2) - stats.norm.cdf(zs1),5)
            starter_mod += (pa_mod[pa]*prob)
            starter_pa += (pa*prob)
            pa += 1
        starter_pa = starter_pa.round(2)
        bp_pa = round(pa_count - starter_pa,2)
        bats = daily.stand[i]
        throws = daily.p_throws[i]
        if bats == "S" and throws == 'R':
            bats = 'L'
        elif bats == "S" and throws == 'L':
            bats = 'R'
        park = factors.query('Handedness == @bats and team == @stadium and year == @c_year').reset_index(drop=True)
        rating = round(rating*park.HR[0],2)
        if bats == throws:
            rating = rating + matchup['plat_disc'][0]/2
        else:
            rating = rating + (matchup['plat_disc'][0]/2*(-1))
    
        rating = round(rating*starter_mod,2)
        matchup = bat.merge(bp,how='outer',on='pitch_type').fillna(0)
        matchup['rating'] = 0
        for q in range(0,len(matchup)):
            bat_r = matchup['pred_hr_x'][q]
            pit_r = matchup['pred_hr_y'][q]
            amt = matchup['percentage'][q]
            if bat_r == 0:
                real_pitches = matchup.query('pred_hr_x != 0')
                matchup['rating'][q] = round((pit_r+(mean(real_pitches.pred_hr_x)*0.9))*amt,2)
            elif pit_r == 0:
                continue
            else:
                matchup['rating'][q] = round((pit_r++bat_r)*amt,2)
        bp_rating = round(sum(matchup.rating),2)
    
        
        # cannot say whether or not there will be a platoon advantage (just yet)(could take the collective handedness)
        
        bp_rating = round(bp_rating*park.HR[0],2)
    
        bp_mod = ((ceil(bp_pa)-bp_pa).round(2)*pa_mod[floor(bp_pa)]) + ((bp_pa-floor(bp_pa)).round(2)*pa_mod[ceil(bp_pa)])
        bp_rating = round(bp_rating*bp_mod,2)
    
        hr_rating = (rating+bp_rating).round(2)
        month = daily['month'][i]
        hr_rating = round(hr_rating * hr_by_month[month],2)
        daily['rating'][i] = hr_rating
    daily = daily.query('rating != 0')
    daily.rating = daily.rating.clip(lower= 0.1)
    final_ratings = final_ratings.append(daily)
final_ratings = final_ratings.reset_index(drop=True)
final_ratings.to_csv('v2_ratings.csv',index=False)
#%% Section 6 - find best weights for observations (FINAL)
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from testing_potency import backtest_unders, backtest_overs
from datetime import datetime
final_ratings = pd.read_csv('v3_ratings.csv')
final_ratings.rating = final_ratings.rating.astype(float)
#final_ratings.rating = round((final_ratings.rating)/2,2)
#final_ratings.rating = round(log(final_ratings.rating),2)

"""
Feature Description:
    over - sportsbook posted percent chance of player hitting a homerun that game
    under - same thing, but to not hit a home run
    rating - user-created feature that will be used in regression to predict
             chance of hitting a home run
"""

"""
Strategies tried:
    rating by self
    rating sqrt by self
    rating log by self
    rating-odds blend WINNER
    ratings sqrt blend
    ratings log blend
    
    New Weather + New park factors
    
    ratings-blend weather 1 no
    ratings-blend weather 1/2 no
    ratings solo under yes over no
    ratings 2x solo
    trying now: ratings-blend 2x weather 1/2 """
#%% Unders threshold testing



best_under = pd.DataFrame()

for i in range(10,95,5):
    start = datetime.now()
    rating_weight = i/100
    
    # This loop will run the numbers for varying levels of weighting the hommade rating vs the sportsbooks own estimation
    """
    Here I am testing different weights between the sportsbook's predicted odds
    and my own rating. The reason I did not simply include the sportsbook odds
    in the logistic regression is because the model tended to give over 95%
    of the weight towards the sportsbook. Since I need a certain level of
    disagreement in order to find value and make bets, I couldn't let the
    predicted chance be that close to the actual chance.
    
    Also - you will not that I have exclusive loops for overs and under, because
    they are created using two separate regression fits. this means that my own
    predicted chance for a player to or to not hit a home run will not sum to 1
    """
    final_ratings['under_rating'] = round((final_ratings.rating*rating_weight) + (final_ratings.under*(1-rating_weight)),3)

    #X = final_ratings[['rating','over','under']]
    X =final_ratings['rating']
    y = final_ratings.hr
    
    #split data to avoid overfitting
    
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
    result = LogisticRegression().fit(X_tr.values.reshape(-1,1),y_tr)#.reshape(-1,1)
    pred = final_ratings['rating']
    final_ratings[['pred_under','pred_over']] = (result.predict_proba(pred.values.reshape(-1,1))).round(3)#.reshape(-1,1)
    
    # the difference between sportsbook and my own - will be key for betting
    
    final_ratings['under_diff'] = final_ratings.pred_under-final_ratings.under
    final_ratings['over_diff'] =final_ratings.pred_over-final_ratings.over
    
    """
    Here I resplit the dataset for avalidation set and a testing set. This may
    not be the proper protocol, but given the relatively small  number of bets
    I am working with, I needed as many observations as I could get, and
    couldn't afford to create a training, validation, AND testing set. This
    resplit is an attempt to keep it random while still using all the observations
    at my disposal
    """
    
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.60,random_state=33)
    
    final_ratings_train = final_ratings.loc[X_tr.index].reset_index(drop=True)
    final_ratings_test = final_ratings.loc[X_te.index].reset_index(drop=True)

    """
    "backtest_unders" and "backtest_overs" are UDF's that allow us to test a
    variety of thresholds, based on 2 metrics: the difference in odds, and a
    minimum for the sportsbook projected odds. My data will go throough these
    thresholds at every weight in the for loop, for both the validation and
    testing set, and then selct the best one based upon the training profit,
    test profit, and number of picks.
    """

    under_profit = backtest_unders(final_ratings_train)
    under_profit = under_profit[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']].rename(columns={'roi':'train_roi','total_profit':'train_profit','num_picks':'train_picks','win_rate':'train_win_rate'})
    under_profit = under_profit.query('train_roi >= 3.0 and train_picks >= 400')
    if under_profit.empty:
        time = datetime.now()-start 
        print(f'NO PICKS: TIME FOR LOOP: {time}')
        continue
    else:
        pass
    under_test = backtest_unders(final_ratings_test)
    under_test = under_test[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']]
    both_under = under_profit.merge(under_test,on=['diff_threshold','pred_hr_threshold'])
    both_under['sum_profit'] = both_under.total_profit + both_under.train_profit
    both_under['sum_picks'] = both_under.num_picks + both_under.train_picks
    both_under['weight'] = i
    if i == 10:
        best_under = both_under
    else:
        best_under = pd.concat([best_under,both_under],ignore_index=True)
    best_under = best_under.sort_values(by='sum_profit',ascending=False)
    time = datetime.now()-start 
    print(f'TIME FOR LOOP: {time}')

#best_under.to_csv('best_unders.csv',index=False)

#%% testing different thresholds (OVERS)

best_over = pd.DataFrame()
"""
since this is so similar to the the section above, I will ask you to refer to
those comments for the loop. It is the same process, just with betting overs
instead of unders"""

for i in range(10,95,5):
    start = datetime.now()
    rating_weight = i/100
    final_ratings['over_rating'] = round((final_ratings.rating*rating_weight) + (final_ratings.over*(1-rating_weight)),3)
    X = final_ratings['over_rating']
    y = final_ratings.hr
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
    result = LogisticRegression().fit(X_tr.values.reshape(-1,1),y_tr)
    pred = final_ratings[['over_rating']]
    final_ratings[['pred_under','pred_over']] = (result.predict_proba(pred.values.reshape(-1,1))).round(3)
    
    final_ratings['under_diff'] = final_ratings.pred_under-final_ratings.under
    final_ratings['over_diff'] =final_ratings.pred_over-final_ratings.over
    
    # resplit for validation
    
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.60,random_state=33)
    
    final_ratings_train = final_ratings.loc[X_tr.index].reset_index(drop=True)
    final_ratings_test = final_ratings.loc[X_te.index].reset_index(drop=True)

    over_profit = backtest_overs(final_ratings_train)
    over_profit = over_profit[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']].rename(columns={'roi':'train_roi','total_profit':'train_profit','num_picks':'train_picks','win_rate':'train_win_rate'})
    over_profit = over_profit.query('train_roi >= 3.5 and train_picks >= 300')
    if over_profit.empty:
        time = datetime.now()-start 
        print(f'NO PICKS: TIME FOR LOOP: {time}')
        continue
    else:
        pass
    over_test = backtest_overs(final_ratings_test)
    over_test = over_test[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']]
    both_over = over_profit.merge(over_test,on=['diff_threshold','pred_hr_threshold'])
    both_over['sum_profit'] = both_over.total_profit + both_over.train_profit
    both_over['sum_picks'] = both_over.num_picks + both_over.train_picks
    both_over['weight'] = i
    if i == 10:
        best_over = both_over
    else:
        best_over = pd.concat([best_over,both_over],ignore_index=True)
    best_over = best_over.sort_values(by='sum_profit',ascending=False)
    time = datetime.now()-start 
    print(f'TIME FOR LOOP: {time}')
    
#arbitrary number of picks, but needed a good number to be more certain it was sustainable

#%% Overflow: creating definitive set based on best criteria and plotting
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
final_ratings = pd.read_csv('v2_ratings.csv')
#final_ratings_test = pd.read_csv('v2_test_ratings.csv')
# create under rating

final_ratings['under_rating'] = round((final_ratings.rating*.2) + (final_ratings.under*.8),3)
X = final_ratings['under_rating']
y = final_ratings.hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
result = LogisticRegression().fit(X_tr.values.reshape(-1,1),y_tr)
pred = final_ratings['under_rating']
final_ratings[['pred_under','pred_over']] = (result.predict_proba(pred.values.reshape(-1,1))).round(3)
final_ratings = final_ratings.drop(columns='pred_over')

# create over rating

final_ratings['over_rating'] = round((final_ratings.rating*.15) + (final_ratings.over*.85),3)
X = final_ratings['over_rating']
y = final_ratings.hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
result = LogisticRegression().fit(X_tr.values.reshape(-1,1),y_tr)
pred = final_ratings['over_rating']
final_ratings[['pred_under_2','pred_over']] = (result.predict_proba(pred.values.reshape(-1,1))).round(3)
final_ratings = final_ratings.drop(columns='pred_under_2')


final_ratings['under_diff'] = final_ratings.pred_under-final_ratings.under
final_ratings['over_diff'] =final_ratings.pred_over-final_ratings.over

# resplit for validation

X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.60,random_state=33)

final_ratings_train = final_ratings.loc[X_tr.index].reset_index(drop=True)
final_ratings_test = final_ratings.loc[X_te.index].reset_index(drop=True)

final_ratings_test[['under_pick','over_pick']] = 0
for i in range(len(final_ratings_test)):
    if final_ratings_test['under_diff'][i] >= .075 and final_ratings_test.under[i] >= .8:
        final_ratings_test.under_pick[i] = 1
    if final_ratings_test.over[i] >= .14 and final_ratings_test['over_diff'][i] >= .025:
        final_ratings_test.over_pick[i] = 1
    continue

sum(final_ratings_test.over_pick)
sum(final_ratings_test.under_pick)

final_ratings_test['profit'] = 0
for i in range(len(final_ratings_test)):
    if final_ratings_test.under_pick[i] == 0 and final_ratings_test.over_pick[i] == 0:
        continue
    elif final_ratings_test.under_pick[i] == 1 and final_ratings_test.hr[i] == 1:
        final_ratings_test.profit[i] = -10
    elif final_ratings_test.over_pick[i] == 1 and final_ratings_test.hr[i] == 0:
        final_ratings_test.profit[i] = -10
    else:
        final_ratings_test.profit[i] = (round(((100/final_ratings_test.under[i])/10)-10,2)*final_ratings_test.under_pick[i])+(round(((100/final_ratings_test.over[i])/10)-10,2)*final_ratings_test.over_pick[i])

sum(final_ratings_test.profit)/((sum(final_ratings_test.over_pick)+sum(final_ratings_test.under_pick))/10)

# plotting test data
df_sorted = final_ratings_test.sort_values('date').copy()
df_sorted = df_sorted.groupby('date').agg(profit=('profit','sum'),over_picks=('over_pick','sum'),under_picks=('under_pick','sum')).reset_index()
# Calculate cumulative profit over time
df_sorted['cumulative_profit'] = df_sorted['profit'].cumsum()
df_sorted['cumulative_profit'] = df_sorted['cumulative_profit']/10
plt.figure(figsize=(12, 6))
#window_size = 3
#df_sorted['smoothed_profit'] = df_sorted['cumulative_profit'].rolling(window=window_size, center=True).mean()
plt.plot(df_sorted['date'], df_sorted['cumulative_profit'], linewidth=3, color='steelblue')

plt.title('2023-25 Cumulative Profit For Test Data', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Units', fontsize=12)
#plt.ylim(bottom=0)
plt.grid(True, alpha=0.3)

plt.xticks(plt.xticks()[0][::21])
plt.xticks(rotation=45)
plt.tight_layout()

plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Break-even')
plt.legend()
plt.text(0.05, 0.85, 'Test Profit: 4.3%', transform=plt.gca().transAxes, 
         fontsize=14, fontweight='bold', verticalalignment='top',
         bbox=dict(boxstyle='square', facecolor='lightblue', alpha=0.8))
plt.text(0.05, 0.75, 'Total Bets: 625', transform=plt.gca().transAxes, 
         fontsize=14, fontweight='bold', verticalalignment='top',
         bbox=dict(boxstyle='square', facecolor='lightblue', alpha=0.8))

# profit by month/year
final_ratings_test['year'] = pd.to_datetime(final_ratings_test['date']).dt.year
test = final_ratings_test.groupby('month').agg(
    profit=('profit','sum'),
    u_picks=('over_pick','sum'),
    o_picks=('under_pick','sum'))
test['picks'] = test.u_picks + test.o_picks
test['roi'] = (test.profit/(test.picks*10))*100

final_ratings_test.to_csv('v2_test_ratings.csv',index=False)
#%% test
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from testing_potency import backtest_unders, backtest_overs
final_ratings = pd.read_csv('v2_ratings.csv')
final_ratings['rating_squared'] =final_ratings.rating**2
X = final_ratings[['rating','rating_squared']]
y = final_ratings.hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
result = LogisticRegression().fit(X_tr.values,y_tr)
result.coef_
final_ratings[['pred_under','pred_over']] = (result.predict_proba(X)).round(3)
final_ratings['under_diff'] = final_ratings.pred_under-final_ratings.under
final_ratings['over_diff'] =final_ratings.pred_over-final_ratings.over
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.60,random_state=40)
final_ratings_train = final_ratings.loc[X_tr.index].reset_index(drop=True)
final_ratings_test = final_ratings.loc[X_te.index].reset_index(drop=True)

over_profit = backtest_overs(final_ratings_train)
over_profit = over_profit[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']].rename(columns={'roi':'train_roi','total_profit':'train_profit','num_picks':'train_picks','win_rate':'train_win_rate'})
over_profit = over_profit.query('train_roi >= 3.1 and train_picks >= 350')
over_test = backtest_overs(final_ratings_test)
over_test = over_test[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']]
both_over = over_profit.merge(over_test,on=['diff_threshold','pred_hr_threshold'])
both_over['sum_profit'] = both_over.total_profit + both_over.train_profit
both_over['sum_picks'] = both_over.num_picks + both_over.train_picks
both_over = both_over.sort_values(by='sum_profit',ascending=False)

under_profit = backtest_unders(final_ratings_train)
under_profit = under_profit[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']].rename(columns={'roi':'train_roi','total_profit':'train_profit','num_picks':'train_picks','win_rate':'train_win_rate'})
under_profit = under_profit.query('train_roi >= 3.0 and train_picks >= 400')
under_test = backtest_unders(final_ratings_test)
under_test = under_test[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']]
both_under = under_profit.merge(under_test,on=['diff_threshold','pred_hr_threshold'])
both_under['sum_profit'] = both_under.total_profit + both_under.train_profit
both_under['sum_picks'] = both_under.num_picks + both_under.train_picks
both_under = both_under.sort_values(by='sum_profit',ascending=False)

#%% other
"""
Results for non-altered ratings:

Overs
    Weight: 15%
    Pred Threshold: 14%
    Diff Threshold: 2.5%
    Train Set: 453, 3.1%
    Test Set: 318, 5.3%
    
Unders
    Weight: 20%
    Pred Threshold: 80%
    Diff Threshold: 7.5%
    Train Set: 491, 3.1%
    Test Set: 307, 3.2%
    
    
    sqrt
    unders
    weight 40
    pred 80
    diff 7.5
    train 477 3.4
    test 300 3.6
    
    log
    unders
    weight 40
    pred 80
    diff 7.5
    train 436 3.6
    test 285 3.8
    
    
    new weather no blend under
    pred 80
    diff 6.5
    train 577 4.0
    test 372 3.5
"""

#%% Separate testing method
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from testing_potency import backtest_overs
final_ratings = pd.read_csv('v2_ratings.csv')
final_ratings['over_rating'] = round((final_ratings.rating*.15) + (final_ratings.over*.85),3)
X = final_ratings['over_rating']
y = final_ratings.hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.70,random_state=33)
result = LogisticRegression().fit(X_tr.values.reshape(-1,1),y_tr)
pred = final_ratings['over_rating']
final_ratings[['pred_under_2','pred_over']] = (result.predict_proba(pred.values.reshape(-1,1))).round(3)
final_ratings = final_ratings.drop(columns='pred_under_2')
final_ratings['over_diff'] =final_ratings.pred_over-final_ratings.over
df = final_ratings.sample(frac=1).reset_index(drop=True)
min_train_size = 34315
test_size = round(51473/4)

results = walk_forward_validation(df,min_train_size,test_size)
def walk_forward_validation(df, min_train_size, test_size):
    results = []
    start = min_train_size
    size = 40
    while start + test_size <= (len(df)-1):
        train = df.iloc[:start]
        test = df.iloc[start:start + test_size]
        
        # find best criteria on train set only
        train_results = backtest_overs(train)
        train_results = train_results.query('num_picks >= 100')
        best_criteria = train_results.sort_values(by='total_profit',ascending=False).head(10)
        best_criteria = best_criteria[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']].rename(columns={'roi':'train_roi','total_profit':'train_profit','num_picks':'train_picks','win_rate':'train_win_rate'})
        # evaluate that criteria on test set
        test_results = backtest_overs(test)
        test_perf = test_results.sort_values(by='total_profit',ascending=False).head(10)
        test_perf = test_perf[['diff_threshold','pred_hr_threshold','num_picks','win_rate','total_profit','roi']]
        best_criteria = best_criteria.merge(test_perf,on=['diff_threshold','pred_hr_threshold'])
        best_criteria['size'] = size
        
        results = results.append(best_criteria)
        start += test_size
        size += 15
    
    return pd.DataFrame(results)