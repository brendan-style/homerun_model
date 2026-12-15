# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 12:00:26 2026

@author: Brendan
"""

import pandas as pd
batters = pd.read_csv('pitches_b2.csv')
bat_20 = pd.read_csv('pitches_b.csv')
batters=pd.concat([batters,bat_20],ignore_index=False).reset_index(drop=True)
batters[['last_name','first_name']] = batters.player_name.str.split(', ', expand=True)
batters.player_name = batters.first_name+" "+batters.last_name
batters = batters.drop(columns=['first_name','last_name'])
bbb = batters.query('in_play ==1')
bbb = bbb.dropna(subset=['estimated_woba_using_speedangle'])
bbb['pull_air'] = bbb.apply(lambda row: 1 if row['spray_angle'] <= -15.0 and row['ground_ball'] == 0 else 0, axis=1)
del bat_20

# create backup rates

bavgs = pd.read_csv('league_avg_rates_1526_0912.csv').drop(columns=['bip','swing','pitch_count'])
grouped = batters.groupby(['player_name','playerid', 'game_year' ]).agg(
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
).query('bip>=10').reset_index()

xgrouped = bbb.groupby(['player_name','playerid', 'game_year' ]).agg(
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
xgrouped = xgrouped[['player_name','playerid','game_year' ,'pull_air','xwobacon','max_ev','ev','la']]

grouped = grouped.merge(xgrouped,on=['player_name','playerid','game_year' ])

grouped = grouped.drop(grouped.query('fly_ball == 0').index).reset_index(drop=True)
grouped['gb/fb'] = (grouped['ground_ball']/grouped['fly_ball'])
pas = batters[['events','playerid','game_year' ]].dropna().groupby(['playerid','game_year' ]).size().reset_index().rename(columns={0:'pa'})
grouped = grouped.merge(pas,on=['playerid','game_year' ])
b_rates = grouped[['player_name','playerid','game_year'  ,'xwobacon','la','ev','max_ev','gb/fb', 'pull_air' ,#'bat_speed',
                 'pitch_count','bip','swing']]
b_rates[['whiff','hh','ld','barrel','weak','swing%','chase%','zcon%','ocon%','hr']] = 0
b_rates['whiff'] = round(grouped['whiff']/grouped['swing'],3)*100
b_rates['hh'] = round(grouped['hh']/grouped['bip'],3)*100
b_rates['ld'] = round((grouped['line_drive'])/grouped['bip'],3)*100
b_rates['hr'] = round((grouped['home_run'])/grouped['pa'],3)*100
b_rates['barrel'] = round((grouped['barrels'])/grouped['bip'],3)*100
b_rates['weak'] = round((grouped['poorly_hit'])/grouped['bip'],3)*100
b_rates['swing%'] = round((grouped['zswing'])/(grouped['zone']),3)*100
b_rates['chase%'] = round((grouped['chase'])/(grouped['pitch_count']-grouped['zone']),3)*100
b_rates['zcon%'] = round((grouped['zcon'])/(grouped['zswing']),3)*100
b_rates['ocon%'] = round((grouped['ocon'])/grouped['chase'],3)*100
b_rates['age'] = grouped.age
b_rates['bbe'] = b_rates.bip
b_rates = b_rates.drop(columns=['bip','swing','pitch_count'])
for i in range(len(b_rates)):
    year = b_rates.game_year[i]
    subset = bavgs.query('game_year == @year').reset_index(drop=True)
    b_rates.iloc[i,3:19] = (b_rates.iloc[i,3:19]/subset.iloc[:,1:]).astype(float).round(2)
rates = b_rates.dropna().query('game_year >= 2018 and bbe >= 200').reset_index(drop=True)

from statistics import mean
from numpy import average
test = pd.DataFrame()
for i in range(len(rates)):
    year = rates.game_year[i] - 1
    p_year = rates.game_year[i] - 3
    name = rates.playerid[i]
    actual = b_rates.query('playerid == @name and game_year == @year').reset_index(drop=True)
    subset =  b_rates.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if subset.empty or actual.empty: continue 
    else: pass
    if len(subset) > 3:
        subset = b_rates.query('playerid == @name and game_year >= @p_year and game_year <= @year').reset_index(drop=True)
    if len(subset) < 3:
        if len(subset) == 1 or (len(subset) == 2 and min(subset.game_year) == p_year) :
            age_n1 = int(actual.age.values) - 1
            age = int(actual.age.values)
            check =  b_rates.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[1] = subset.game_year[1]-1
                subset.age[1] = subset.age[1]-1
                subset.bbe[1] = round(mean(b_rates.bbe))
                subset.iloc[1:,3:19] = 1
                subset.max_ev[1] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp =  rates.query('playerid == @pid and age == @age')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,3:18].values - actual.iloc[:,3:18].values).astype(float))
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
            check =  b_rates.query('age == @age_n1 and game_year != 2026').reset_index(drop=True)
            if check.empty:
                subset = pd.concat([subset, subset.loc[[0]]], ignore_index=True)
                subset.game_year[2] = subset.game_year[2]-1
                subset.age[2] = subset.age[2]-1
                subset.bbe[2] = round(mean( rates.bbe))
                subset.iloc[2:,3:19] = 1
                subset.max_ev[2] = 0.9
                subset = subset.sort_values(by='game_year',ascending=True).reset_index(drop=True)
            else:
                comp_list = pd.DataFrame()
                age = age_n1+1
                n1_actual = pd.DataFrame(subset.loc[0]).T.reset_index(drop=True)
                for q in range(len(check)):
                    pid = check.playerid[q]
                    comp =  rates.query('playerid == @pid and age == @age')
                    if comp.empty:
                        continue
                    diff = abs((comp.iloc[:,3:18].values - n1_actual.iloc[:,3:18].values).astype(float))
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
    #actual['bip'] = subset.bip[2]
    actual['post_hr'] = rates.hr[i]
    test = pd.concat([test,actual],ignore_index=True)
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt    
import xgboost as xgb
from sklearn.metrics import r2_score
import numpy as np

test = test.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)
# testing different methods for best rmse
X = test.drop(columns=['game_year','player_name','playerid','post_hr'])
y = test.post_hr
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
