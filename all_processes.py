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


hitters = pd.read_csv('all_batters.csv').query('year > 2020') # need to split dataset into 2 for storage purposes
hitters = hitters.rename(columns={'last_name, first_name':'name','player_id':'playerid'}).sort_values(by='pa',ascending=False)
hitters = hitters.drop_duplicates(subset=['name','playerid'], keep='first').reset_index(drop=True)
date_s = '2021-03-01'
date_f = '2026-10-01'
pitches = pd.read_csv('pitches_b2.csv')
for i in range(len(hitters)):
    #year = int(hitters.year[i])
    try: stats = bb.statcast_batter(date_s,date_f,hitters.playerid[i])
    except ParserError: stats = bb.statcast_batter(date_s,date_f,hitters.playerid[i])
    stats = stats.query('game_type == "R"').dropna(subset='pitch_type') # regular season only
    stats = stats[~stats['pitch_type'].isin(['SC','PO','CS','EP',nan,'AB','IN','FA','UN'])] # eliminating obscure pitch types and non-pitches
    stats['in_play'] = (stats['description'] == 'hit_into_play').astype(int)
    test = stats.groupby('game_year').agg(bip=('in_play','sum')).reset_index().query('bip >= 1') # need to have a BIP for season to qualify
    stats = stats[stats.game_year.isin(test.game_year)]
    if stats.empty:
        continue
    stats = stats[['game_year','game_date','player_name','pitch_type','release_speed','events','description','stand','p_throws',
             'bb_type','zone','launch_speed','spin_axis','launch_angle','release_spin_rate','estimated_woba_using_speedangle','woba_value','hit_distance_sc',
             'launch_speed_angle','attack_angle','attack_direction','swing_path_tilt','age_bat','age_pit','bat_speed','swing_length','hc_x','hc_y','pitcher']]
    stats['playerid'] = hitters.playerid[i]
    pitches = pd.concat([pitches,stats],ignore_index=True)

pitches = pitches.drop_duplicates().reset_index(drop=True)
pitches.to_csv('pitches_b2.csv',index=False)

#%% same process, but for pitchers
import pybaseball as bb
import pandas as pd
from numpy import nan
from pandas.errors import ParserError

pitchers = pd.read_csv('all_pitchers.csv').query('year > 2020')
pitchers = pitchers.rename(columns={'last_name, first_name':'name','player_id':'playerid'}).sort_values(by='pa',ascending=False).reset_index(drop=True)
pitchers = pitchers.drop_duplicates(subset=['name','playerid'], keep='first').reset_index(drop=True)
pitches = pd.read_csv('pitches_p2.csv')
date_s = '2021-03-01'
date_f = '2026-11-01'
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
pitches.to_csv('pitches_p2.csv',index=False)
#%% Section 2: altering datasets

"""
Adding and editing columns that will allow us to make our feature columns
"""

# pitchers
import pandas as pd
from unidecode import unidecode
from numpy import arctan, pi
pitchers = pd.read_csv('pitches_p1.csv')
#pitchers = pd.read_csv('pitches_p2.csv')

# Removing bunts and intentional strikes from the analysis
pitchers = pitchers.rename(columns={'pitcher':'pitcherid'})
pitchers = pitchers[~(pitchers['description'].str.contains('bunt', case=False))]
pitchers = pitchers[~pitchers['events'].isin(['sac_bunt','sac_bunt_double_play'])]
pitchers = pitchers[~(pitchers['description'].str.contains('intent_ball', case=False))]

# distinction between blocked or not and foul_tip/swinging_strike doesn't matter

pitchers['description'] = pitchers['description'].str.replace('swinging_strike_blocked', 'swinging_strike')
pitchers['description'] = pitchers['description'].str.replace('blocked_ball', 'ball')
pitchers['description'] = pitchers['description'].str.replace('foul_tip', 'swinging_strike') 

# code to change bb types, probably don't need it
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
pitchers[['last_name','first_name']] = pitchers.player_name.str.split(', ', expand=True)
pitchers = pitchers.rename(columns={'pitcher':'pitcherid'})
pitchers['pitcher'] = pitchers.first_name+" "+pitchers.last_name
pitchers = pitchers.drop(columns=['first_name','last_name','player_name'])
pitchers['pitch_type'] = pitchers['pitch_type'].replace({'FO': 'FO/FS', 'FS': 'FO/FS'})
pitchers = pitchers[~(((pitchers['pitch_type'] == 'KN') & (pitchers['p_throws'] == 'L')) | ((pitchers['pitch_type'] == 'FA')))]
pitchers['pitcher'] = pitchers['pitcher'].apply(unidecode).str.replace(' Jr.', '', regex=True, case=False)
# horizontal movement changes on handedness, so I take absolute value
#pitchers['pfx_x'] = abs(pitchers.pfx_x)
pitchers.to_csv('pitches_p1.csv',index=False)
#pitchers.to_csv('pitches_p2.csv',index=False)


#%% batters
import pandas as pd
from unidecode import unidecode
from numpy import arctan
#batters = pd.read_csv('pitches_b1.csv')
batters = pd.read_csv('pitches_b2.csv')

# Removing bunts and intentional strikes from the analysis
batters = batters[~(batters['description'].str.contains('bunt', case=False))]
batters = batters[~batters['events'].isin(['sac_bunt','sac_bunt_double_play'])]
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
batters[['last_name','first_name']] = batters.player_name.str.split(', ', expand=True)
batters.player_name = batters.first_name+" "+batters.last_name
batters['player_name'] = batters['player_name'].apply(unidecode).str.replace(' Jr.', '', regex=True, case=False)
batters = batters.drop(columns=['first_name','last_name'])
batters['pitch_type'] = batters['pitch_type'].replace({'FO': 'FO/FS', 'FS': 'FO/FS'})
batters = batters[~(((batters['pitch_type'] == 'KN') & (batters['p_throws'] == 'L')) | ((batters['pitch_type'] == 'FA')))]

#batters.to_csv('pitches_b1.csv',index=False)
batters.to_csv('pitches_b2.csv',index=False)
#%% 
"""
League average rates for batters - no split by pitch type or handedness unlike
pitchers, since goal for all pitch types from hitter perspective is the same
"""
import pandas as pd
batters = pd.read_csv('pitches_b1.csv')
bat_20 = pd.read_csv('pitches_b2.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
del bat_20
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
pas = batters[['events','game_year']].dropna().groupby('game_year').size().reset_index().rename(columns={0:'pa'})


avg_g = batters.groupby('game_year').agg(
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
avg_bb = fbb.groupby(['game_year']).agg(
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
avg_g = avg_g.merge(pas,on='game_year')
rates2 = avg_g[['game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air']]
rates2[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
rates2['whiff'] = round(avg_g['whiff']/avg_g['swing'],3)*100
rates2['hh'] = round(avg_g['hh']/avg_g['bip'],3)*100
rates2['ld'] = round((avg_g['line_drive'])/avg_g['bip'],3)*100
rates2['hr'] = round((avg_g['home_run'])/avg_g['pa'],3)*100
rates2['barrel'] = round((avg_g['barrels'])/avg_g['bip'],3)*100
rates2['weak'] = round((avg_g['poorly_hit'])/avg_g['bip'],3)*100
rates2['zswing%'] = round((avg_g['zswing'])/(avg_g['zone']),3)*100
rates2['chase%'] = round((avg_g['chase'])/(avg_g['pitch_count']-avg_g['zone']),3)*100
rates2['zcon%'] = round((avg_g['zcon'])/(avg_g['zswing']),3)*100
rates2['ocon%'] = round((avg_g['ocon'])/avg_g['chase'],3)*100
rates2.to_csv('league_avg_b.csv',index=False)

#%%
"""
league average rate for pitchers, for each year, average for each pitch type
for L and R throwing
"""
import pandas as pd

pitchers = pd.read_csv('pitches_p1.csv')
bat_20 = pd.read_csv('pitches_p2.csv')
pitchers=pd.concat([pitchers,bat_20],ignore_index=False).reset_index(drop=True)
del bat_20
fbb = pitchers.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
pas = pitchers[['home_run','game_year','pitch_type','events']].dropna().groupby(['game_year','pitch_type']).agg(
    pa=('events','size'),
    home_run=('home_run','sum')).reset_index()
pas['hr'] = round((pas['home_run'])/pas['pa'],3)*100
pas = pas.drop(columns=['pa','home_run'])
# getting PA count for home run percentage - will be pitch specific but not hand specific
grouped = pitchers.groupby(['pitch_type','p_throws','game_year']).agg(
velo=('release_speed', 'mean'),
spin_rate=('release_spin_rate', 'mean'),
bip=('in_play','sum'),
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

xgrouped = fbb.groupby(['game_year','pitch_type','p_throws']).agg(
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
#xgrouped = xgrouped[['p_throws','game_year','pitch_type','pull_air','xwobacon','ev','la']]
grouped = grouped.merge(xgrouped,on=['p_throws','game_year','pitch_type'])
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
#grouped = grouped.merge(pas,on=['game_year','pitch_type'])
grouped = grouped.query('pitch_type != "UN"')
rates2 = grouped[['game_year','pitch_type','p_throws','xwobacon',
             'la','ev','gb/fb','x_move','z_move','extension','velo','spin_rate']]
rates2[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%']] = 0
rates2['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates2['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates2['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates2['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates2['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates2['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates2['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates2['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates2['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates2 = rates2.merge(pas,on=['game_year','pitch_type'])
rates2.to_csv('league_avg_p.csv',index=False)

#%% creating training set (batters)
import pandas as pd
batters = pd.read_csv('pitches_b1.csv')
bat_20 = pd.read_csv('pitches_b2.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
del bat_20
# this dataframe is just to get split dates for eligible seasons

f_group = batters.groupby(['player_name','playerid', 'game_year']).agg(
home_run =('home_run','sum'),
bip=('in_play','sum')
).query('game_year >= 2017 and bip >= 210').reset_index()
f_group['post_hr'] = 0
f_group['pre_pa'] = 0
f_group['post_pa'] = 0
grouped = pd.DataFrame()
"""
this for loop accmplishes 2 things:
    for eligible seasons, gives us the post bbe split home run rate for our target variable
    also for those seasons, gives us only their stats pre-split
"""
while min(f_group.post_pa) <= 200:
    for i in range(len(f_group)):
        if f_group.post_pa[i] > 210:
            continue
        else:
            pass
        try:
            name = f_group.playerid[i]
            year = f_group.game_year[i]
            check = batters[((batters['playerid'] == name)& (batters['game_year'] == year))]
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-200)).idxmax()+1
            split = check.game_date[row]
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','pitcher','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)
            f_group['bip'][i] = sum(ppa.in_play)
            subset= check[check.index <= row]
            sub_bb = check[((check.index <= row)&(check['estimated_woba_using_speedangle'] >= 0)&(check.in_play == 1))]
            sub_bb['pull_air'] = sub_bb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
            sub_group = subset.groupby(['player_name','playerid', 'game_year']).agg(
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
            xgrouped = sub_bb.groupby(['player_name','playerid', 'game_year']).agg(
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
            sub_group = sub_group.merge(xgrouped,on=['player_name','playerid', 'game_year'])
            sub_group = sub_group.drop(sub_group.query('fly_ball == 0').index).reset_index(drop=True)
            if sub_group.empty:
                continue
            sub_group['gb/fb'] = (sub_group['ground_ball']/sub_group['fly_ball'])
            sub_group.home_run = f_group.home_run[i]
            sub_group['pa'] = f_group.pre_pa[i]
            sub_group['post_hr'] = round((f_group['post_hr'][i])/f_group['post_pa'][i],4)*100
            grouped = pd.concat([grouped,sub_group],ignore_index=True)
        except ValueError:
            continue


rates = grouped[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
rates['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates['zswing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates['age'] = grouped.age
rates['bbe'] = rates['bip']
rates['post_hr'] = grouped.post_hr


rates2=pd.read_csv('league_avg_b.csv')
#rates = pd.read_csv('batters_trainset_presplitdata_11_20.csv')
rates = rates.drop(columns=['pitch_count','bip','swing'])


for i in range(len(rates)):
    year = rates.game_year[i]
    subset = rates2.query('game_year == @year').reset_index(drop=True)
    rates.iloc[i,3:19] = (rates.iloc[i,3:19]/subset.iloc[:,1:]).astype(float).round(2)
    rates.post_hr[i] = rates.post_hr[i]/subset.hr[0]
rates.post_hr = rates.post_hr.round(2)

# now getting full-length seasons for prior info + comp data

fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
grouped = batters.groupby(['player_name','playerid', 'game_year']).agg(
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
).query('bip >= 10').reset_index()
xgrouped = fbb.groupby(['player_name','playerid', 'game_year']).agg(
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
grouped = grouped.merge(xgrouped,on=['player_name','playerid', 'game_year'])
grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
pas = batters[['events','playerid','game_year']].dropna().groupby(['playerid','game_year']).size().reset_index().rename(columns={0:'pa'})
grouped = grouped.merge(pas,on=['playerid','game_year'])
rates_g = grouped[['player_name','playerid','game_year','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates_g[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
rates_g['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates_g['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates_g['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates_g['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates_g['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates_g['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates_g['zswing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates_g['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates_g['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates_g['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates_g['age'] = grouped.age
rates_g['bbe'] = grouped.bip
rates_g = rates_g.drop(columns=['pitch_count','bip','swing'])
for i in range(len(rates_g)):
    year = rates_g.game_year[i]
    subset = rates2.query('game_year == @year').reset_index(drop=True)
    rates_g.iloc[i,3:19] = (rates_g.iloc[i,3:19]/subset.iloc[:,1:]).astype(float).round(2)
#del grouped, xgrouped, year,i,subset,pas
del check,f_group,fbb,name,pas,popa,ppa,row,split,sub_bb,sub_group,xgrouped,year
rates_g.to_csv('comp_data_b.csv',index=False)
rates = rates.iloc[:,:23]
"""
in order to find out which prior seasons most closely resemble a player's stats,
I am running a regression to get the weights for all inputs on descriptive HR
rate, not predictive. If I were to use the post split HR rate, then I would be
regressing on that data to find weights to regress on that data again later,
which feels like data leakage


import xgboost as xgb
from sklearn.model_selection import train_test_split
X = rates.iloc[:,3:18]
y = rates.post_hr
#X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.75,random_state=4)
b_model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=4, # max number of splits for each tree
    #subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # similar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse")
b_model = b_model.fit(X_tr, y_tr)
feature_weights = pd.Series(b_model.feature_importances_, index=X.columns)
del X,y,b_model,X_tr,X_te,y_tr,y_te
"""
#rates = rates.iloc[:,:22]
comp_columns = ['max_ev','whiff','hh','zswing%','chase%','zcon%','ocon%']
from statistics import mean
from numpy import inf,nan,average

test = pd.DataFrame()
for i in range(len(rates)):
    n2comp = 0
    actual = pd.DataFrame(rates.loc[i]).T.reset_index(drop=True)
    year = rates.game_year[i]
    n1_cyear = year - 1
    p_year = rates.game_year[i] - 2
    name = rates.playerid[i]
    subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if subset.empty: continue 
    else: pass
    if len(subset) > 3:
        subset = rates_g.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    subset.iloc[-1:] = actual
    # getting the players overall average for their actual data
    """
    if len(subset)==1: avgs = subset
    else: avgs = subset.drop(columns=['game_year']).groupby(['player_name','playerid']).mean().round(2).reset_index()
    """
    all_stats = rates_g.query('playerid == @name and game_year >= @p_year and game_year < @year').reset_index(drop=True)
    so_far = rates.query('playerid == @name').reset_index(drop=True)
    all_stats = pd.concat([all_stats,so_far],ignore_index=True)
    avg_cols = all_stats.columns[3:19].tolist()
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
            check = rates_g.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty or len(check) < 3:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[1] = subset.game_year[1]-1
                subset.age[1] = subset.age[1]-1
                subset.bbe[1] = round(mean(rates_g.bbe))
                subset.iloc[1:,3:19] = 1
                subset.max_ev[1] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                n2comp = 1
            else:
                comp_list = pd.DataFrame()
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp = rates_g.query('playerid == @pid and age == @age')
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
                    subset.iloc[1:,3:19] = 1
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
                    result[['playerid','player_name','game_year','age']] = name,subset.player_name[0],(n1_cyear),age_n1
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
                subset.iloc[2:,3:19] = 1
                subset.max_ev[2] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                age_n1 -= 1
                age -= 1
                n1act = pd.DataFrame(subset.loc[0]).T
                check = rates_g.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
                if check.empty or len(check) < 3:
                    subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                    subset.game_year[2] = subset.game_year[2]-1
                    subset.age[2] = subset.age[2]-1
                    subset.bbe[2] = round(mean(rates_g.bbe))
                    subset.iloc[2:,3:19] = 1
                    subset.max_ev[2] = 0.9
                    subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
                else:
                    comp_list = pd.DataFrame()
                    for q in range(len(check)):
                        pid = check.playerid[q]
                        comp = rates_g.query('playerid == @pid and age == @age')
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
                        subset.iloc[2:,3:19] = 1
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
                        result['bbe'] = round(sum(check.bbe)/5)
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
    avgs = avgs.add_suffix('_avg').reset_index(drop=True)
    actual[avgs.columns] = avgs
    test = pd.concat([test,actual],ignore_index=True)
#test = test.drop(columns=['player_name_avg','playerid_avg','game_year_avg'])
test = test.replace([inf,inf],nan).dropna().reset_index(drop=True)
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from math import sqrt
from sklearn.model_selection import train_test_split
import xgboost as xgb
X = test.drop(columns=['playerid','player_name','game_year','post_hr'])
y = test.post_hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.75,random_state=4)
y_te = pd.DataFrame(y_te)
b_model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.04, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=6, # max number of splits for each tree
    subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # similar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse")
b_model = b_model.fit(X_tr, y_tr)
expected_order = b_model.get_booster().feature_names
X_te = X_te[expected_order]
y_te['new_hr'] = b_model.predict(X_te).round(2)
sqrt(mean_squared_error(y_te.post_hr, y_te.new_hr))/mean(y)
r2_score(y_te.post_hr, y_te.new_hr)
"""
Metrics are good, had much better on first model but didn't save og version :(
r2_score - 0.45
RMSE - 0.40
RMSE MOE - 0.38
"""
test.to_csv('train_data_b.csv',index=False)
#%% pitch specific data for past seasons to backfill info
import pandas as pd
batters = pd.read_csv('pitches_b1.csv')
bat_20 = pd.read_csv('pitches_b2.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
del bat_20
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
grouped = batters.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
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
).query('bip >= 10').reset_index()
xgrouped = fbb.groupby(['player_name','playerid', 'game_year','pitch_type']).agg(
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
grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
pas = batters[['events','playerid','game_year','pitch_type']].dropna().groupby(['playerid','game_year','pitch_type']).size().reset_index().rename(columns={0:'pa'})
grouped = grouped.merge(pas,on=['playerid','game_year','pitch_type'])
rates_g = grouped[['player_name','playerid','game_year','pitch_type','xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
rates_g[['whiff','hh','ld','barrel','weak','zswing%','chase%','zcon%','ocon%','hr']] = 0
rates_g['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates_g['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates_g['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates_g['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates_g['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates_g['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates_g['zswing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates_g['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates_g['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates_g['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates_g['age'] = grouped.age
rates_g['bbe'] = grouped.bip
rates_g = rates_g.drop(columns=['pitch_count','bip','swing'])
rates2 = pd.read_csv('league_avg_b.csv')
for i in range(len(rates_g)):
    year = rates_g.game_year[i]
    subset = rates2.query('game_year == @year').reset_index(drop=True)
    rates_g.iloc[i,4:20] = (rates_g.iloc[i,4:20]/subset.iloc[:,1:]).astype(float).round(2)
#del grouped, xgrouped, year,i,subset,pas
rates_g.to_csv('batter_pitch_data.csv',index=False)
#%% creating our training data (pitchers)
import pandas as pd
batters = pd.read_csv('pitches_p1.csv')
bat_20 = pd.read_csv('pitches_p2.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
del bat_20
"""
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
"""
# this dataframe is just to get split dates for eligible seasons

f_group = batters.groupby(['pitcher','pitcherid', 'game_year','pitch_type']).agg(
home_run =('home_run','sum'),
bip=('in_play','sum')
).query('game_year >= 2017 and bip >= 110').reset_index()
f_group['post_hr'] = 0
f_group['pre_pa'] = 0
f_group['post_pa'] = 0
grouped = pd.DataFrame()
"""
this for loop accmplishes 2 things:
    for eligible seasons, gives us the post bbe split home run rate for our target variable
    also for those seasons, gives us only their stats pre-split
"""

while min(f_group.post_pa) <= 100:
    for i in range(len(f_group)):
        if f_group.post_pa[i] > 110:
            continue
        else:
            pass
        try:
            name = f_group.pitcherid[i]
            year = f_group.game_year[i]
            pitch = f_group.pitch_type[i]
            check = batters[((batters['pitcherid'] == name)& (batters['game_year'] == year) & (batters['pitch_type'] == pitch))]
            check = check.sort_values(by='game_date',ascending = True).reset_index(drop=True)
            row = (check['in_play'].cumsum() == (f_group.bip[i]-100)).idxmax()+1
            split = check.game_date[row]
            ppa = check.iloc[:row].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            popa = check.iloc[row:].drop_duplicates(subset=['game_date','batter','events','release_speed','pitch_type']).dropna(subset='events')
            f_group['home_run'][i] = sum(ppa.home_run)
            f_group['post_hr'][i] = sum(popa.home_run)
            f_group['pre_pa'][i] = len(ppa)
            f_group['post_pa'][i] = len(popa)
            f_group['bip'][i] = sum(ppa.in_play)
            subset= check[check.index <= row]
            sub_bb = check[((check.index <= row)&(check['estimated_woba_using_speedangle'] >= 0)&(check.in_play == 1))]
            sub_bb['pull_air'] = sub_bb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
            sub_group = subset.groupby(['pitcher','pitcherid', 'game_year', 'pitch_type','p_throws']).agg(
            velo=('release_speed', 'mean'),
            spin_rate=('release_spin_rate', 'mean'),
            bip=('in_play','sum'),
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
            xgrouped = sub_bb.groupby(['pitcher','pitcherid', 'game_year']).agg(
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
            sub_group = sub_group.merge(xgrouped,on=['pitcher','pitcherid', 'game_year'])
            sub_group = sub_group.drop(sub_group.query('fly_ball == 0').index).reset_index(drop=True)
            if sub_group.empty:
                continue
            sub_group['gb/fb'] = (sub_group['ground_ball']/sub_group['fly_ball'])
            sub_group.home_run = f_group.home_run[i]
            sub_group['pa'] = f_group.pre_pa[i]
            sub_group['post_hr'] = round((f_group['post_hr'][i])/f_group['post_pa'][i],4)*100
            grouped = pd.concat([grouped,sub_group],ignore_index=True)
        except ValueError:
            continue

rates = grouped[['pitcher','pitcherid','game_year','pitch_type','p_throws','xwobacon',
             'la','ev','gb/fb','swing','pitch_count','bip','x_move','z_move','extension','velo','spin_rate']]
rates[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
rates['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
rates['hh'] = round(grouped['hh']/grouped['bip'],3)*100
rates['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
rates['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
rates['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
rates['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
rates['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
rates['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
rates['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
rates['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
rates['age'] = grouped.age
rates['bbe'] = rates['bip']
rates['post_hr'] = grouped.post_hr

rates2=pd.read_csv('league_avg_p.csv')
rates = rates.drop(columns=['pitch_count','bip','swing'])

for i in range(len(rates)):
    year = rates.game_year[i]
    pitch = rates.pitch_type[i]
    throws = rates.p_throws[i]
    subset = rates2.query('game_year == @year and pitch_type == @pitch and p_throws == @throws').reset_index(drop=True)
    rates.iloc[i,5:24] = (rates.iloc[i,5:24]/subset.iloc[:,3:]).astype(float).round(2)
    rates.post_hr[i] = rates.post_hr[i]/subset.hr[0]
rates.post_hr = rates.post_hr.round(2)
rates = rates.dropna().reset_index(drop=True)


# now getting prior season backup for comp data
fbb = batters.query('in_play ==1')
fbb = fbb.dropna(subset=['estimated_woba_using_speedangle'])
fbb['pull_air'] = fbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)

grouped = batters.groupby(['pitcher','pitcherid', 'game_year', 'pitch_type','p_throws']).agg(
velo=('release_speed', 'mean'),
spin_rate=('release_spin_rate', 'mean'),
bip=('in_play','sum'),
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
age=('age_pit','mean')).query('bip >= 10').reset_index()
xgrouped = fbb.groupby(['pitcher','pitcherid', 'game_year','pitch_type']).agg(
tot_wob =('estimated_woba_using_speedangle','sum'),
max_ev=('launch_speed','max'),
hh=('hh', 'sum'),
barrels =('barrel','sum'),
poorly_hit=('weak','sum'),
fly_ball =('fly_ball','sum'),
ground_ball =('ground_ball','sum'),
line_drive =('line_drive','sum'),
#bat_speed=('bat_speed','mean'), #only factored on bip to ensure mostly competitve swings
pull_air=('pull_air','sum'),
ev=('launch_speed','mean'),
la=('p_zone','mean'),
count=('pitch_type','size'),
new_count=('in_play','sum')).reset_index()
xgrouped['xwobacon'] = round(xgrouped['tot_wob']/xgrouped['count'],3)
xgrouped['pull_air'] = round(xgrouped['pull_air']/xgrouped['new_count'],3)
xgrouped = xgrouped.drop(columns=['tot_wob','count'])
#xgrouped = xgrouped[['pitcher','pitcherid','game_year','pitch_type','pull_air','xwobacon','max_ev','ev','la']]

grouped = grouped.merge(xgrouped,on=['pitcher','pitcherid', 'game_year','pitch_type'])

grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
pas = batters[['events','pitcherid','game_year','pitch_type']].dropna().groupby(['pitcherid','game_year','pitch_type']).size().reset_index().rename(columns={0:'pa'})
grouped = grouped.merge(pas,on=['pitcherid','game_year','pitch_type'])
rates_g = grouped[['pitcher','pitcherid','game_year','pitch_type','p_throws','xwobacon',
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
for i in range(len(rates_g)):
    try:
        year = rates_g.game_year[i]
        pitch = rates_g.pitch_type[i]
        throws = rates_g.p_throws[i]
        subset = rates2.query('game_year == @year and pitch_type == @pitch and p_throws == @throws').reset_index(drop=True)
        rates_g.iloc[i,5:24] = (rates_g.iloc[i,5:24]/subset.iloc[:,3:]).astype(float).round(2)
    except ValueError:
        rates_g = rates_g.drop(i)

rates_g.to_csv('comp_data_p.csv',index=False)
del check,f_group,fbb,name,pas,popa,ppa,row,split,sub_bb,sub_group,xgrouped,year

""" DONT NEED, EVALUATING ONLY ON PITCH SHAPE

# now getting same_season regression weights to be used for data comp
import xgboost as xgb
from sklearn.model_selection import train_test_split
X = rates.iloc[:,5:18]
y = rates.post_hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.75,random_state=33)
b_model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=4, # max number of splits for each tree
    subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # similar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse")
b_model = b_model.fit(X_tr, y_tr)
feature_weights = pd.Series(b_model.feature_importances_, index=X.columns)
"""
from statistics import mean
from numpy import inf,nan,average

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
        subset = grouped.query('pitcherid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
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
test = test.iloc[:,:94]
test = test.drop(columns=['pitch_type_n1','pitch_type_n2','p_throws_n1','p_throws_n2'])
test = test.replace([inf,inf],nan).dropna().reset_index(drop=True)
test[['is_fastball','is_offspeed']] = 0
for i in range(len(test)):
    if test.pitch_type[i] in ['FF','FC','SI']:
        test.is_fastball[i] = 1
    elif test.pitch_type[i] in ['CH','FO/FS','KN']:
        test.is_offspeed[i] = 1
    else:
        continue

import xgboost as xgb
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from math import sqrt  
from sklearn.model_selection import train_test_split
X = test.drop(columns=['game_year','pitcher','pitcherid','p_throws','pitch_type','post_hr'])
y = test.post_hr
X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.75,random_state=42)
b_model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=4, # max number of splits for each tree
    subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # similar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse")
b_model = b_model.fit(X_tr, y_tr)
new_hr = b_model.predict(X_te).round(2)
sqrt(mean_squared_error(y_te, new_hr))/mean(y)
r2_score(new_hr, y_te)
"""
METRICS SCORE:
    significantly improved
    0.42 r2_score
    0.29 RMSE
    0.28 RMSE MOE
"""
test.to_csv('train_data_p.csv',index=False)
rates_g.to_csv('pitchers_compdata_11_19.csv',index=False)
#%% fixing up our odds dataframe
import pybaseball as bb
import pandas as pd
# UDF written with help from claude
def parse_game_date(date_str, year):
    import re
    from datetime import datetime
    cleaned = re.sub(r'\(\d\)', '', date_str)
    cleaned = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', cleaned)
    cleaned = cleaned.split(', ', 1)[-1].strip()
    return datetime.strptime(f"{cleaned} {year}", "%b %d %Y").strftime("%Y-%m-%d")
# adding stadium codes
archive = pd.read_csv('all_odds_empty.csv')
ids = pd.read_excel('HR_factors.xlsx')[['Stadium','team']].drop_duplicates()
ids = ids.rename(columns={'team':'home'})
archive = archive.merge(ids,on='home')
# adding zip codes
ids = pd.read_excel('HR_factors.xlsx')[['Stadium','zip','year']].drop_duplicates()
archive['year'] = archive['game_date'].str[:4].astype(int)
archive = archive.merge(ids,on=['Stadium','year'])
team_list=list(archive.Stadium.unique())
year_list=list(archive['game_date'].str[:4].unique().astype(int))
for year in year_list:
    for team in team_list:
        if team == 'AZ':
            all_games = bb.schedule_and_record(year,'ARI')
        elif team == 'ATH' and year < 2025:
            all_games = bb.schedule_and_record(year,'OAK')
        elif team == 'CWS':
            all_games = bb.schedule_and_record(year,'CHW')
        elif team == 'WSH':
            all_games = bb.schedule_and_record(year,'WSN')
        else:
            all_games = bb.schedule_and_record(year,team)
        all_games['Year'] = year
        all_games['date_clean'] = all_games.apply(lambda row: parse_game_date(row['Date'], row['Year']), axis=1)
        all_games = all_games.query('Home_Away == "Home"').reset_index(drop=True)
        all_games = all_games[['Tm','D/N','date_clean']].rename(columns={'date_clean':'game_date','Tm':'Stadium'})
        all_games['Stadium'] = team
        subset = archive.query('Stadium == @team and year == @year')
        subset = subset.merge(all_games,on=['Stadium','game_date'])
        if team == team_list[0] and year == year_list[0]:
            game_times = subset
        else:
            game_times = pd.concat([game_times,subset],ignore_index=True)

game_times.to_csv('gametimes.csv',index=False)
game_times = game_times[['home','game_date','D/N']].drop_duplicates()
archive = archive.merge(game_times,on=['home','game_date'],how='left')
archive = archive.drop_duplicates(subset=['playerid','game_date'])
archive.to_csv('ratings_v5.csv',index=False)
#%% Now that we have night or day, getting temperature and humidity at approx. gametime
import pandas as pd
from relevant_udfs import get_historical_avg
archive = pd.read_csv('ratings_v5.csv')[['zip','game_date','Stadium','D/N']].drop_duplicates().reset_index(drop=True)
totals = pd.DataFrame()
for i in range(len(totals),len(archive)):
    zc = archive['zip'][i]
    date = archive['game_date'][i]
    if zc == 2215:
        zc = '02215'
    if zc == 0: # toronto specific
        if int(date[6:7]) > 4:
            zc = '14174'
            if archive['D/N'][i] == 'D':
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
            avgs[['zip','game_date']] = archive['zip'][i],date
            #avgs = pd.DataFrame([avgs]).rename(columns={'temperature_2m':'temp','relativehumidity_2m':'rel_hum'})
            totals = pd.concat([totals,avgs],ignore_index=True)
            totals.to_csv('temps.csv',index=False)
            continue
    else:
        pass
    if archive['D/N'][i] == 'D':
        avgs = get_historical_avg(zc, date, 12, 16)
    else:
        avgs = get_historical_avg(zc, date, 19, 22)
    avgs = pd.DataFrame([avgs]).rename(columns={'temperature_2m':'temp','relativehumidity_2m':'rel_hum'})
    avgs[['zip','game_date']] = zc,date
    totals = pd.concat([totals,avgs],ignore_index=True)
    totals.to_csv('temps.csv',index=False)

totals['zip'] = totals['zip'].astype(int)
games = archive.merge(totals,on=['zip','game_date'])
games = games.drop_duplicates(subset=['zip','game_date'])
archive[['temp','rel_hum']] = totals[['temp','rel_hum']]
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
games[['adj_temp','adj_hum']] = games[['temp','rel_hum']]
for i in range(len(games)):
    if games.Stadium[i] in domes:
        if games.roof[i] == 'closed':
            if games.Stadium[i] == 'MIL':
                if games.temp[i] + 20 >= 62:
                    games.adj_temp[i] = 62
                    continue
                else:
                    games.adj_temp[i] = games.temp[i] + 20
                    continue
            elif games.Stadium[i] == 'SEA':
                games.adj_hum[i] =  dome_th[games.Stadium[i]]['humidity']
                continue
            else:
                pass
            games.adj_temp[i] =  dome_th[games.Stadium[i]]['temp']
            games.adj_hum[i] =  dome_th[games.Stadium[i]]['humidity']
        else:
            pass
    else:
         pass
archive = pd.read_csv('ratings_v5.csv')
archive = archive.merge(games,on=['zip','game_date','Stadium','D/N','year'],how='left')
archive.to_csv('ratings_v5.csv',index=False)
#%% establishing our models (included in next section)
import pandas as pd
import xgboost as xgb
# pitchers
prates = pd.read_csv('train_data_p.csv')
X = prates.drop(columns=['game_year','pitcher','pitcherid','p_throws','pitch_type','post_hr'])
y = prates.post_hr
p_model = xgb.XGBRegressor(
    n_estimators=2000, # most trees possible
    learning_rate=0.05, # weight of each new tree on the overall prediction, 0.05 is relatively low
    max_depth=4, # max number of splits for each tree
    subsample=0.8, # trains on a sample of the training sample, 80% of train data in this case
    colsample_bytree=0.8, # similar to subsample, but now features instead of observations
    random_state=42,
    #early_stopping_rounds=50, # stops after this many trees if learning not improving
    eval_metric="rmse")
p_model = p_model.fit(X, y)
p_model.save_model("p_model.json")
# batters
brates = pd.read_csv('train_data_b.csv')
X = brates.drop(columns=['playerid','player_name','game_year','post_hr'])
y = brates.post_hr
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
b_model.save_model("b_model.json")
del X,y, brates,prates
#%% rates and models are in place - now we can calculate ratings

"""
have to add temps after the fact

"""
import pandas as pd
from numpy import average
from unidecode import unidecode
from relevant_udfs import modify_batters,modify_pitchers
import subprocess
import tempfile
import os
import pandas as pd
from io import StringIO
from statistics import mean, StatisticsError
pa_per_game = {1: 4.65,2: 4.55,3: 4.43,4: 4.33,5: 4.24,6: 4.13,7: 4.01,8: 3.90,9: 3.77}
factors = pd.read_excel('HR_factors.xlsx')
teams = list(factors.team.drop_duplicates())
table = pd.read_csv('ratings_v5.csv').query('game_date >= "2023-04-26"')
batters = pd.read_csv('pitches_b2.csv').query('game_year >= 2023')
pitchers = pd.read_csv('pitches_p2.csv').query('game_year >= 2023')
dates = list(table.game_date.unique())
date = '2023-04-26'
for i in range(329,326,-1):
    del dates[i]
for i in range(166,150,-1):
    del dates[i]
updates = dates[::5]
updates[31] = '2024-04-18'
updates[63] = '2025-04-26'
updates[93] = '2026-04-08'
# dropping dates that are too early
"""for i in sorted({19,20}, reverse=True):
    del updates[i]"""
#%%
index = 0
totals = pd.DataFrame()
for date in dates:
    if date < "2025-05-11":
        continue
    month = int(date[5:7])
    day = int(date[8:])
    year = int(date[:4])
    daily = table.query('game_date == @date').reset_index(drop=True)
    r_code = f"""
    library(baseballr)
    team_ids <- c(108:121, 133:147, 158)
    all_rosters <- lapply(team_ids, function(x) {{ roster <- try(mlb_rosters(team_id = x, season = {year}, roster_type = 'active', date='{date}'), silent = TRUE); if(!inherits(roster, "try-error")) {{ roster$team_id <- x; roster }} }})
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
    if date in updates:
        if date != '2026-08-27':
            d1 = updates[index]
            d2 = updates[index+1]
            if int(d1[:4]) != int(d2[:4]):
                d2 = f"{int(d1[:4])}-10-01"
                bat_sub = batters[batters.playerid.isin(list(table.query('game_date >= @d1 and game_date <= @d2')['playerid'].unique()))]
                index += 1
            else:
                index += 1
                bat_sub = batters[batters.playerid.isin(list(table.query('game_date >= @d1 and game_date <= @d2')['playerid'].unique()))]
        else:
            bat_sub = batters[batters.playerid.isin(list(table.query('game_date >= @date')['playerid'].unique()))]
        pit_sub = pitchers[pitchers.pitcherid.isin(list(players['playerid'].unique()))]
        try:bcr = modify_batters(bat_sub,date)
        except StatisticsError: modify_batters(bat_sub,date)
        try: pcr = modify_pitchers(pit_sub,date)
        except StatisticsError: pcr = modify_pitchers(pit_sub,date)
    else:
        pass
    bc_rates = bcr.merge(players,on='playerid').drop_duplicates()
    pc_rates = pcr.merge(players.rename(columns={'playerid':'pitcherid'}),on='pitcherid').drop_duplicates()
    # bull pen stats
    bullpen_stats = pd.DataFrame()
    for team in teams:
        scope = pc_rates.query('team == @team')
        if scope.empty:
            continue
        scope = scope[~scope.pitcherid.isin(daily.pitcherid)]
        scope = scope.query('recent_pc < 50 or avg_bf < 12')
        pitch_list = list(scope.pitch_type.unique())
        team_bps = pd.DataFrame()
        for pitch in pitch_list:
            pbp = scope.query('pitch_type == @pitch')
            pbp = pbp.groupby('pitch_type').apply(
                lambda g: pd.Series({'pred_hr':average(g['pred_hr'], weights=g['pc']),
                'pitch_count': g['pc'].sum()})).reset_index().round(2)
            pbp['pitching_team'] = team
            team_bps = pd.concat([team_bps,pbp],ignore_index=True)
        team_bps = team_bps.reset_index(drop=True)
        total_count = team_bps['pitch_count'].sum()
        team_bps['percentage'] = (team_bps['pitch_count']/total_count).astype(float)
        bullpen_stats = pd.concat([team_bps,bullpen_stats],ignore_index=True)
    bullpen_stats = bullpen_stats.round(3)
    daily[['starter_bf','starter_sd','starter_rating','bullpen_rating','hit_adv','fg_hr','sc_hr']] = 0
    for i in range(len(daily)):
        if daily.bullpen_rating[i] != 0:
            continue
        b_name = daily.playerid[i]
        p_name = daily.pitcherid[i]
        stadium = daily.home[i]
        pa_count=pa_per_game[daily['#'][i]]
        if daily.team[i] == daily.home[i]:
            opp_bp = daily.away[i]
        else:
            opp_bp = daily.home[i]
        bp = bullpen_stats.query('pitching_team == @opp_bp').reset_index(drop=True)
        bat = bc_rates.query('playerid == @b_name').reset_index(drop=True)
        pitch = pc_rates.query('pitcherid == @p_name').reset_index(drop=True)
        if not bat.empty and not pitch.empty:
            matchup = bat.merge(pitch,how='outer',on='pitch_type').fillna(0)
            matchup['rating'] = 0
            matchup = matchup.sort_values(by='pred_hr_x',ascending = False)
            matchup = matchup.drop_duplicates(subset='pitch_type',keep='first').reset_index(drop=True)
            matchup['percentage'] = round(matchup.pc/sum(matchup.pc),3)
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
            daily.starter_rating[i] = round(sum(matchup.rating),2)
        else: continue
        bf_mean = pitch.avg_bf[0]
        bf_std = pitch.std_bf[0]
        if bf_std != bf_std or bf_std == 0:
            bf_std = round(mean(pc_rates.query('avg_bf >= 11.0')['std_bf'].dropna()),2)
        else:
            pass
        """
        starter_pa = 0
        pa = 1
        spot = int(daily['#'][i])
        for p in range(spot,spot+37,9):
            zs1 = round((p-bf_mean)/bf_std,2)
            zs2 = round(((p+9)-bf_mean)/bf_std,2)        
            prob = round(st.norm.cdf(zs2) - st.norm.cdf(zs1),5)
            starter_pa += (pa*prob)
            pa += 1
        daily.starter_pa[i] = starter_pa.round(2)
        daily.bullpen_pa[i] = round(pa_count - starter_pa,2)
        """
        daily.starter_bf[i] = pitch.avg_bf[0]
        daily.starter_sd[i] = pitch.std_bf[0]
        
        bats = daily.stand[i]
        throws = daily.p_throws[i]
        if bats == "S" and throws == 'R':
            bats = 'L'
        elif bats == "S" and throws == 'L':
            bats = 'R'
            
        if bats != throws:
            daily['hit_adv'][i] = 1
        else:
            pass
        park = pd.DataFrame()
        while park.empty:
            park = factors.query('Handedness == @bats and team == @stadium and year == @year').reset_index(drop=True)
        daily.fg_hr[i] = park.HR
        daily.sc_hr[i] = park.savant_hr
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
        daily.bullpen_rating[i] = round(sum(matchup.rating),2)
    daily = daily.query('fg_hr > 0.00')
    totals = pd.concat([totals,daily],ignore_index=True)


totals = totals.query('bullpen_rating != 0.00')
totals = totals.drop_duplicates(subset=['playerid','game_date','over'],keep='last')
totals.to_csv('ratings_v6.csv',index=False)

#%% regression to determine HR prob
import pandas as pd
from statistics import mean
ratings = pd.read_csv('ratings_v6.csv').query('bullpen_rating <= 6')
# fill in NaN values
sdm = round(mean(ratings.starter_sd.dropna()),1)
ratings = ratings.fillna(sdm)
ratings['is_day'] = ratings.apply(lambda row: 1 if row['D/N'] == 'D'  else 0, axis = 1)
from sklearn.linear_model import LogisticRegression
#import xgboost as xgb
from sklearn.model_selection import train_test_split
# first, calc expected over profit
X = ratings[['over','under','starter_bf','starter_sd','starter_rating','bullpen_rating','hit_adv','fg_hr','sc_hr','adj_temp','adj_hum','is_day']]
y = ratings['hr']


#%% test across multiple random states
from relevant_udfs import backtest_overs
best_overs = pd.DataFrame()
for i in range(max(best_overs.rstate)+1,31):
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.6,random_state=i)
    result = LogisticRegression().fit(X_tr,y_tr)
    test = ratings.loc[X_te.index]
    test[['pred_under','pred_over']] = (result.predict_proba(X_te)).round(3)
    test['over_diff'] = test.pred_over-test.over
    oprof = backtest_overs(test)
    oprof['rstate'] = i
    best_overs = pd.concat([best_overs,oprof],ignore_index=True)
best_overs.to_csv('over_wip.csv',index=False)
#best_overs = pd.read_csv('thirty_test_sim_over.csv')
over_eval = best_overs.groupby(['diff_threshold','pred_hr_threshold']).agg(
    picks=('num_picks','sum'),
    wins=('wins','sum'),
    losses=('losses','sum'),
    profit=('total_profit','sum')).sort_values(by='profit',ascending=False).reset_index()
over_eval['win_rate'] = round(over_eval.wins/over_eval.picks,3)*100
over_eval['roi'] = round(over_eval.profit/(over_eval.picks*10),4)*100
over_eval['picks_per_sim'] = round(over_eval.picks/30)

pick_test = best_overs.query('pred_hr_threshold == 0.12 and diff_threshold == 0.025')
# 25 profitable
# 1 break-even (within $20 of 0)
# 4 loss
best_overs.to_csv('thirty_test_sim_over.csv',index=False)
# loop that will give me the test inputs for graphing purposes


test_bank = pd.DataFrame()
for i in range(1,31):
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.6,random_state=i)
    result = LogisticRegression().fit(X_tr,y_tr)
    test = ratings.loc[X_te.index]
    test[['pred_under','pred_over']] = (result.predict_proba(X_te)).round(3)
    test['over_diff'] = test.pred_over-test.over
    test_bank = pd.concat([test_bank,test],ignore_index=True)

sim_bank = test_bank.query('over >= 0.12 and over_diff >= 0.025')
years = sim_bank.year.value_counts()
sim_bank['profit'] = round((((100/sim_bank.over)/10)*sim_bank.hr)-10,2)
years = sim_bank.groupby(['player_name','playerid']).agg(
    picks=('year','count'),
    profit=('profit','sum'),
    wins=('hr','sum'),
    over=('over','mean'),
    pred_over=('pred_over','mean')).reset_index()
years['over_diff'] = years.pred_over-years.over
years['win_rate'] = round(years.wins/years.picks,3)*100
years['roi'] = round(years.profit/(years.picks*10),4)*100
pos = years.query('profit > 0')
#%%
from relevant_udfs import backtest_unders
best_unders = pd.DataFrame()
for i in range(max(best_unders.rstate)+1,31):
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.6,random_state=i)
    result = LogisticRegression().fit(X_tr,y_tr)
    test = ratings.loc[X_te.index]
    test[['pred_under','pred_over']] = (result.predict_proba(X_te)).round(3)
    test['under_diff'] = test.pred_under-test.under
    uprof = backtest_unders(test)
    uprof['rstate'] = i
    best_unders = pd.concat([best_unders,uprof],ignore_index=True)
#best_unders.to_csv('under_wip.csv',index=False)
under_eval = best_unders.groupby(['diff_threshold','pred_hr_threshold']).agg(
    picks=('num_picks','sum'),
    wins=('wins','sum'),
    losses=('losses','sum'),
    profit=('total_profit','sum')).reset_index()
under_eval['win_rate'] = round(under_eval.wins/under_eval.picks,3)*100
under_eval['roi'] = round(under_eval.profit/(under_eval.picks*10),4)*100
under_eval['picks_per_sim'] = round(under_eval.picks/30)

pick_test = best_unders.query('pred_hr_threshold == 0.8 and diff_threshold == 0.035')
# 24 profitable
# 2 break-even (within $20 of 0)
# 4 loss
best_unders.to_csv('thirty_test_sim_under.csv',index=False)

test_bank = pd.DataFrame()
for i in range(1,31):
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,train_size=.6,random_state=i)
    result = LogisticRegression().fit(X_tr,y_tr)
    test = ratings.loc[X_te.index]
    test[['pred_under','pred_over']] = (result.predict_proba(X_te)).round(3)
    test['under_diff'] = test.pred_under-test.under
    test_bank = pd.concat([test_bank,test],ignore_index=True)

sim_bank = test_bank.query('under >= 0.8 and under_diff >= 0.035')
years = sim_bank.year.value_counts()
sim_bank['profit'] = sim_bank.apply(lambda row: round((((100/row['under'])/10))-10,2) if row['hr'] == 0 else -10, axis = 1)
years = sim_bank.groupby(['player_name','playerid']).agg(
    picks=('year','count'),
    profit=('profit','sum'),
    wins=('hr','sum'),
    under=('under','mean'),
    pred_under=('pred_under','mean')).reset_index()
years['under_diff'] = years.pred_under-years.under
years['win_rate'] = 100-round(years.wins/years.picks,3)*100
years['roi'] = round(years.profit/(years.picks*10),4)*100
#%%
6.33*(833/1272)+1.64*(439/1272)
(36000/33169)*1272
# 4.7% profit margin on pro-rated 1381 picks a year
1381*0.047
# profit of 65 units

