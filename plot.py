"""Draw only the six complete TP4 runs. Requires Matplotlib."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
with Path(__file__).with_name('summary.csv').open() as f:
    runs = list(csv.DictReader(f))
series = [('native', 'Native AdaServe', '#006b70', 'o'),
          ('ar', 'Adapted vLLM AR', '#ab4729', 's')]
ink = '#1e3046'
plt.rcParams.update({'font.size':11, 'text.color':ink, 'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False, 'axes.edgecolor':'#b5c3d1'})
fig = plt.figure(figsize=(12,7.7), facecolor='white')
gs = fig.add_gridspec(2,6, height_ratios=[1.35,1], left=.06, right=.98, top=.84,
                      bottom=.135, wspace=.88, hspace=.65)
fig.text(.06,.94,'Qwen2.5-32B-Instruct   /   TP4',weight='bold',fontsize=19)
fig.text(.06,.9,'Four A100 80 GB GPUs   ·   Full prefill and decode   ·   One run per method and trace',fontsize=11)
fields = [('common_attainment_pct','Request SLO attainment'), ('common_goodput','Goodput  (tokens/s)'),
          ('class_33.6_pct', '33.6 ms class'), ('class_50_pct','50 ms class'), ('class_150_pct','150 ms class')]
for i,(key,title) in enumerate(fields):
    axis = fig.add_subplot(gs[0,i*3:i*3+3] if i<2 else gs[1,(i-2)*2:(i-1)*2])
    axis.set_title(title,loc='left',fontweight='bold',pad=12,fontsize=13)
    axis.grid(axis='y',color='#dde4ea',linewidth=.9)
    axis.set_axisbelow(True)
    axis.set_xticks([2.4,3.4,4.2])
    axis.set_xlim(2.22,4.38)
    axis.tick_params(length=0,pad=6)
    if i == 1:
        axis.set_ylim(0,1000)
        axis.yaxis.set_major_locator(MultipleLocator(250))
    else:
        axis.set_ylim(-5,105)
        axis.set_yticks([0,25,50,75,100] if i == 0 else [0,50,100])
        axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for method,label,color,marker in series:
        records=sorted([r for r in runs if r['method']==method], key=lambda r:float(r['rps']))
        xs,ys=[float(r['rps']) for r in records],[float(r[key]) for r in records]
        axis.plot(xs,ys,label=label,lw=2.4,color=color,marker=marker,
                  markersize=9 if method=='native' else 6,ls='-' if method=='native' else '--',
                  markerfacecolor='white' if method=='ar' else color,markeredgewidth=1.6)
        if i<2:
            for x,y in zip(xs,ys):
                txt=f'{y:.2f}%' if i==0 else f'{y:.2f}'
                dy=-19 if i==0 and method=='ar' else 10
                axis.annotate(txt,(x,y),xytext=(0,dy),textcoords='offset points',color=color,
                              ha='center',weight='bold',fontsize=10)
    if i==0:
        fig.legend(*axis.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.985,.99),ncol=2,frameon=False)
    if i==4:
        axis.text(.5,.58,'Both methods at 100%', transform=axis.transAxes,ha='center',fontsize=10)
fig.text(.52,.066,'Nominal arrival rate  (requests/s)',ha='center',weight='bold')
fig.text(.52,.026,'Lines connect observed points. The 150-request diagnostic and the TP2 smoke test are excluded.',
         ha='center',fontsize=10,color='#526378')
fig.savefig(args.output,dpi=155,metadata={'Software':'Matplotlib'})
