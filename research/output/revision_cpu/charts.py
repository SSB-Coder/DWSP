"""Rebuild supplementary charts from verified tables. No PDF or model imports."""
from pathlib import Path
import csv,io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
def table(k):
    with (D/'tables'/(k+'.csv')).open() as f:return list(csv.DictReader(f))
teal='#006f69';gray='#52697c';dark='#142f46';warm='#b44518'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':dark,'axes.labelcolor':dark,'axes.titleweight':'bold','axes.titlesize':12,'axes.titlepad':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':dark,'xtick.major.size':0,'ytick.major.size':0,'axes.grid':True,'grid.color':'#dde5e9','axes.axisbelow':True,'legend.frameon':False,'axes.titlelocation':'left'})
def save(fig,n):
    data=io.BytesIO();fig.savefig(data,format='png',dpi=210,facecolor='white');plt.close(fig)
    path=D/'source'/('fig'+str(n)+'.png')
    if not path.exists() or path.read_bytes()!=data.getvalue():path.write_bytes(data.getvalue())
def signed(n):return ('+' if n>0 else '−')+f'{abs(n):.2f}'
f,ax=plt.subplots(figsize=(9.3,4.25),layout='constrained')
ax.grid(axis='y',visible=False);ax.axvline(0,color=gray,lw=1.2)
ax.axhspan(-.5,.5,color='#e4f2f1',zorder=-1)
ax.axhline(4.5,color=gray,lw=.8)
labels=['G  ·  matched head','G′  ·  full head','H  ·  numerical','I  ·  with vectors','J2  ·  fixed layer','G  ·  screened 447','G  ·  eligible 720','G  ·  unscaled 200']
for j,r in enumerate(table('contrasts')):
    lo,x,hi=[float(r[k]) for k in ('lo','gap','hi')]
    c=teal if j==0 else '#355c8c' if j<5 else warm
    ax.plot([lo,hi],[j,j],color=c,lw=2.3)
    ax.scatter([x],[j],s=55,color=c,marker='D' if not j else 'o',zorder=4)
    ax.text(8.15,j,f'{x:+.3f}   [{signed(lo)}, {signed(hi)}]',va='center',fontsize=10.2,weight='bold' if not j else 'normal')
ax.set_ylim(7.6,-.7);ax.set_xlim(-5,15.2);ax.set_xticks(range(-4,9,2));ax.set_yticks(range(8),labels)
ax.set_title('Forced success   /   F minus comparator in percentage points, 95% intervals')
save(f,11)
t=table('stop')
f,ax=plt.subplots(1,2,figsize=(9.3,3.20),width_ratios=[1.5,1],layout='constrained')
for a in ax:a.grid(axis='y',visible=False)
for j,(k,c) in enumerate(zip('FG',[teal,warm])):
    rec=next(x for x in t if x['tag']==k)
    z=[int(rec[k]) for k in ('source','paraphrase','pair','behavior','joint')]
    ys=np.arange(5)+.36*j
    ax[0].barh(ys,z,height=.32,color=c,label=k)
    for i,n in enumerate(z):ax[0].text(n+.5,ys[i],str(n),va='center',fontsize=10)
ax[0].set(yticks=np.arange(5)+.18,yticklabels=['Source','Paraphrase','Both','Pass with no loss','Also strict preference'],ylim=(4.7,-.5),xlim=(0,30))
ax[0].set_title('First segment   /   per 900 attempts')
ax[0].legend(loc='lower right',ncol=2)
for j,rec in enumerate(t[:7]):
    n=int(rec['lost'])
    ax[1].barh(j,66,color='#d8e2e7',height=.60)
    if j:ax[1].barh(j,n,color=teal if j%2 else warm,height=.6)
    ax[1].text(68,j,str(n) if j else '—',va='center')
ax[1].set(yticks=np.arange(7),yticklabels=['Baseline']+[x['tag'] for x in t[1:7]],ylim=(6.65,-.65),xlim=(0,77),xticks=[0,20,40,66])
ax[1].set_title('Lost out of 66 baseline hits')
save(f,12)
