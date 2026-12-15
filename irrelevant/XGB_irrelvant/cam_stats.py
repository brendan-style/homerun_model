# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 11:27:19 2026

@author: Brendan
"""
693645
#%% pitch mix graph
import pybaseball as bb
import pandas as pd
import matplotlib.pyplot as plt
stats = bb.statcast_pitcher('2026-09-29','2026-09-29',693645)
orders = stats[['pitch_type','n_thruorder_pitcher']]#.query('pitch_type != "SL" and pitch_type != "PO" and n_thruorder_pitcher != 4')
freq = pd.crosstab(orders["n_thruorder_pitcher"], orders["pitch_type"], normalize="index") * 100
pitch_order = ["FF", "FC", "SI", "CU"]
freq = freq[pitch_order]

ax = freq.plot(kind="bar", figsize=(9, 5), width=0.8, rot=0)

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f%%", padding=2, fontsize=8)

ax.set_xlabel("TTO")
ax.set_ylabel("Usage")
ax.set_title("Cam Schlittler's Mix on Tuesday By TTO")
ax.legend(title="Pitch Type")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()

"""
notes:
    obvi almost tripled his curve usage
    FF well above average usage
    14% FC/SI first time -> 20% 2/3 time
    curve 1-5: whiff + chase
curve 2-7: chase
curve 9-2: chase
curve 19-2 CS
curve 20-3: whiff
curve 47-2: CS
"""
#%% pitch velo graph
import pybaseball as bb
import pandas as pd
import matplotlib.pyplot as plt
from statistics import mean
import numpy as np
stats = bb.statcast_pitcher('2026-03-25','2026-09-28',693645)
stats = stats.sort_values(by=['game_date','inning','outs_when_up','pitch_number'],ascending=True)
orders = stats[['pitch_type','game_date','inning','outs_when_up','pitch_number','release_speed']].dropna().reset_index(drop=True)
orders['pitch_count'] = orders.groupby("game_date").cumcount() + 1
# test for avg pitch_count
max_counts = orders.groupby('game_date').agg(count=('pitch_count','max'))
mean(max_counts['count']) # 92
# rolling fastball velo
avg_velos = orders.groupby(['game_date','pitch_type']).agg(velo=('release_speed','mean')).reset_index()
avg_velos = avg_velos.sort_values("game_date")
avg_velos["start_num"] = avg_velos["game_date"].rank(method="dense").astype(int)
pivot = avg_velos.pivot(index="start_num", columns="pitch_type", values="velo").drop(columns=['SL','PO','CU'])
rolling = pivot.rolling(window=5, min_periods=1).mean()
fig, ax = plt.subplots(figsize=(9, 5))
for pitch in pivot.columns:
    line, = ax.plot(rolling.index, rolling[pitch], marker="o", label=pitch)
ax.set_xticks(pivot.index)
ax.set_xlabel("Start Number")
ax.set_ylabel("Velo")
ax.set_title("Rolling Fastball Velo")
ax.legend(title="Pitch Type")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
# velo by pitch count
fbonly = orders.query('pitch_type == "FF" or pitch_type == "SI"')
count_velos = fbonly.groupby('pitch_count').agg(velo=('release_speed','mean')).reset_index()

#rolling = count_velos.rolling(window=5, min_periods=1).mean()
count_velos['pitch_count'] = (count_velos["pitch_count"] / 5).round() * 5
rolling = count_velos.groupby('pitch_count').agg(velo=('velo','mean')).reset_index()
#rolling = rolling.query('pitch_count <= 95')
fig, ax = plt.subplots(figsize=(9, 5))
line, = ax.plot(rolling.pitch_count, rolling.velo, marker="o", label=pitch)
ax.set_xticks(rolling.pitch_count)
ax.set_yticks(np.arange(96, 99.5, 0.5))
ax.set_xlabel("Pitch Count")
ax.set_ylabel("Velo")
ax.set_title("Fastball Velo by Pitch Count")
plt.tight_layout()
plt.show()
#%% check if low fastballs and curves in the same atback yielded more whiffs
import pybaseball as bb
import pandas as pd
import matplotlib.pyplot as plt
from statistics import mean
import numpy as np
stats = bb.statcast_pitcher('2026-09-29','2026-09-29',693645)
stats = stats[['description','pitch_type','at_bat_number','pitch_number','zone']]
lowfb = stats.query('pitch_type != "CU" and (zone > 6 and zone < 10) or zone == 13 or zone == 14')
lowfb = lowfb.at_bat_number.drop_duplicates()
stats = stats.merge(lowfb,on='at_bat_number')
"""
6 instances of low FB and low curve within 2 pitches: 2 whiffs, 2 called strikes, and 4 chases
"""

highfb = stats.query('pitch_type != "CU" and (zone < 4 and zone >= 1) or zone == 11 or zone == 12')
highfb = lowfb.at_bat_number.drop_duplicates()
stats = stats.merge(highfb,on='at_bat_number')
