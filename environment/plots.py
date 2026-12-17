"""Generate the three report figures with Matplotlib. Run rebuild.py first."""
import csv, json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
t=p/'tables'
(p/'figures').mkdir(exist_ok=True)
read=lambda a:list(csv.DictReader(a.open(encoding='utf8')))
s=json.loads((t/'summary.json').read_text())
ink='#102D46'; teal='#087766';steel='#456780';fog='#DFE7EC';text='#374F64';clay='#AA5324'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
 'axes.labelcolor':text,'xtick.color':text,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
 'xtick.major.pad':7,'ytick.major.pad':9,'svg.fonttype':'none'})
def save(fig,n):
    for f in ('png','svg'):
        fig.savefig(p/'figures'/(n+'.'+f),format=f,dpi=215,facecolor='white')
    plt.close(fig)
def stage():
    fig,ax=plt.subplots(figsize=(9.6,2.6))
    fig.subplots_adjust(left=.209,right=.83,bottom=.09,top=.91)
    rows=sorted(s['by_stage'],key=lambda r:-r['energy_kwh'])
    for j,r in enumerate(rows):
        v=r['energy_kwh']*1000
        color=teal if j==0 else '#67849A'
        ax.barh(j,v,height=.49,color=color)
        ax.text(v+.34,j,f'{v:.2f} Wh',ha='left',va='center',fontsize=11.5,weight='bold',color=ink)
        ax.text(28.0,j,f"{r['share_pct']:.1f}%",ha='right',va='center',fontsize=11.5,color=color if not j else text,weight='bold')
    ax.set_yticks(range(5),[r['stage'] for r in rows]);ax.set_xlim(0,22.7);ax.set_ylim(4.55,-.55)
    ax.set_xticks([]);ax.axvline(0,color=steel,lw=.65)
    save(fig,'stage_electricity')
def energy():
    r=read(p/'experiment_log.csv')
    fig,ax=plt.subplots(figsize=(9.6,2.75))
    fig.subplots_adjust(left=.14,right=.96,top=.78,bottom=.19)
    for i in range(3):
        vals=lambda mod:next(v for v in r if v['comparison']=='Replay/'+mod and int(float(v['seed']))==i)
        pair=[vals('B3'),vals('B4')]
        x=[float(k['energy_kwh'])*1000 for k in pair]
        ax.plot(x,[i,i],c='#B4C6D1',lw=2.7,zorder=2)
        for j,colour in enumerate((steel,teal)):
            ax.scatter(x[j],i,s=105,c=colour,edgecolor='white',marker=['o','s'][j],lw=.9,zorder=3)
            ax.text(x[j]+(.003 if j==0 else -.003),i,f'{x[j]:.3f}',color=colour,weight='bold',ha='left' if j==0 else 'right',va='center',fontsize=11)
    ax.set_xlim(.043,.136);ax.set_ylim(2.5,-.5);ax.set_yticks(range(3),[f'Seed {i}' for i in range(3)])
    ax.set_xticks([.05,.07,.09,.11,.13]);ax.grid(axis='x',color=fog,lw=.8)
    ax.legend(handles=[Line2D([],[],color=steel,ls='none',marker='o',markersize=8,label='Ordinary fusion'),
        Line2D([],[],color=teal,ls='none',marker='s',markersize=8,label='Class-weighted fusion')],frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.02,1.01),handletextpad=.12,fontsize=11)
    ax.text(1,1.13,'Wh per fit',transform=ax.transAxes,va='center',ha='right',color=text)
    save(fig,'replay_by_seed')
def scaling():
    fig,ax=plt.subplots(figsize=(9.6,2.6))
    fig.subplots_adjust(left=.22,right=.87,bottom=.2,top=.84)
    for i,j in enumerate([1,3,2,4]):
        r=s['scenarios'][j]; y=[3.4,2.5,1,0.1][i]
        x=r['energy_kwh']
        ax.barh(y,x,color=[teal,steel][i%2],height=.61)
        ax.text(x+.10,y,f'{x:.3f}',va='center',color=ink,weight='bold',fontsize=11)
    ax.set_ylim(-.38,3.88);ax.set_xlim(0,7);ax.set_xticks(range(8))
    ax.set_yticks([3.4,2.5,1,0.1],['10×   Same budget','10×   Wider search','100×   Same budget','100×   Wider search'])
    ax.grid(axis='x',color=fog,lw=.8);ax.axvline(0,color=steel,lw=.65)
    ax.text(0,1.065,'Estimated electricity (kWh)',transform=ax.transAxes,ha='left',color=text,weight='bold',fontsize=11)
    save(fig,'scaled_search')
stage();energy();scaling()
