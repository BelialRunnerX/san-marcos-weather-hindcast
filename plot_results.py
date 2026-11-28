"""Create the two tracked figures from run outputs."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',default='results')
args=parser.parse_args()
p=Path(args.results)
d=json.loads((p/'metrics.json').read_text())
t=pd.read_csv(p/'trials.csv')
colors={'random':'#6379a3','mcts':'#ce724b','guided':'#2b8679'}
names={'random':'Random search','mcts':'MCTS','guided':'Guided MCTS','persistence':'Persistence','seasonal':'Seasonal median'}
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#f7f5f0','axes.facecolor':'#f7f5f0','text.color':'#233147','axes.labelcolor':'#233147','axes.titlecolor':'#233147','axes.spines.top':False,'axes.spines.right':False,'grid.color':'#dedbd4'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.3),layout='constrained',gridspec_kw={'width_ratios':[1.1,1.]})
for method,color in colors.items():
    g=t[t['mode']==method].copy()
    g['best']=g.groupby('seed').validation_mae.cummin()
    wide=g.pivot(index='trial',columns='seed',values='best')
    ax.plot(wide.index,wide.median(axis=1),label=names[method],color=color,lw=2.3,marker='o',ms=3)
    ax.fill_between(wide.index,wide.min(axis=1),wide.max(axis=1),color=color,alpha=.12)
ax.set(xlabel='Unique candidate evaluations per search',ylabel='Best-so-far validation MAE (°C)',title='Equal-budget search on 2020–22 folds')
ax.grid(axis='y');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(frameon=False)
mods=d['models']
ids=list(mods)
mae=[mods[k]['MAE_C'] for k in ids]
bx.barh([names[k] for k in ids],mae,color=[colors.get(k,'#a5a296') for k in ids],height=.52,zorder=2)
for y,x in enumerate(mae): bx.text(x+.04,y,f'{x:.2f}',va='center')
bx.invert_yaxis();bx.set_xlim(right=max(mae)*1.18)
bx.set(xlabel='Held-out MAE (°C)',title=f'2023–25 test · common {d["test_n"]:,} dates')
bx.grid(axis='x',zorder=0)
fig.suptitle('San Marcos | Predicting tomorrow’s high from one station',fontsize=18,fontweight='bold')
fig.savefig(p/'summary.png',dpi=155);plt.close(fig)

q=pd.read_csv(p/'predictions.csv',parse_dates=['target_date'])
last=q.tail(90)
fig,(ax,bx)=plt.subplots(2,1,figsize=(11.6,7.8),layout='constrained',gridspec_kw={'height_ratios':[1.1,1.]})
ax.plot(last.target_date,last.y.astype(float),label='Observed',color='#233147',lw=2)
ax.plot(last.target_date,last.random.astype(float),label='Random-search SVR',color=colors['random'],lw=1.7)
ax.plot(last.target_date,last.persistence.astype(float),label='Persistence',color='#a5a296',lw=1.25,ls='--')
ax.set(ylabel='Daily high (°C)',title='Last 90 scored dates');ax.grid(axis='y');ax.legend(ncols=3,frameon=False)
regimes=list(mods['persistence']['regimes'])[1:]
x=np.arange(len(regimes))
for i,k in enumerate(['persistence','seasonal','random','mcts','guided']):
    bx.bar(x+(i-2)*.155,[mods[k]['regimes'][r]['MAE_C'] for r in regimes],width=.145,color=colors.get(k,('#a5a296' if i==0 else '#887c69')),label=names[k],zorder=2)
bx.set_xticks(x, [r+f'\n(n={mods["persistence"]["regimes"][r]["n"]})' for r in regimes])
bx.set(ylabel='MAE (°C)',title='Where performance changes');bx.legend(ncols=3,frameon=False);bx.grid(axis='y',zorder=0)
fig.suptitle('How the hindcast handles stable, hot and rapidly cooling days',fontsize=16,fontweight='bold')
fig.savefig(p/'error-regimes.png',dpi=155)
