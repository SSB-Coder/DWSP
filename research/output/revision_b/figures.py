"""Rebuild the ten revision figures, retaining the source notebook figures separately."""
from analysis import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ink='#142f46'; teal='#00796f'; orange='#ba4b22'; blue='#345fa2'; lilac='#83549e'; gray='#5e7182'
pal=[teal,orange,blue,lilac,gray]; labels=['F','G',"G′",'H','I']; codes='FGPHI'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold','axes.titlesize':12,'axes.titlepad':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,'axes.grid':True,'grid.color':'#dce5ea','grid.linewidth':.75,'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9.8,'lines.linewidth':2.15,'axes.labelpad':7,'axes.titlelocation':'left'})
def axes(n=1,h=3.2,ratio=None):
 f,ax=plt.subplots(1,n,figsize=(8.6,h),layout='constrained',gridspec_kw={'width_ratios':ratio} if ratio else {})
 f.set_constrained_layout_pads(w_pad=.075,h_pad=.08,wspace=.075)
 return ax
def save(n):
 import io
 o=io.BytesIO();plt.savefig(o,dpi=210,format='png',facecolor='white')
 dest=A/('fig%02d.png'%n)
 if not dest.exists() or dest.read_bytes()!=o.getvalue():dest.write_bytes(o.getvalue())
 plt.close()
def bars(ax,names,vals,colors,fmt='{:.1f}',extra=1.2):
 ax.grid(axis='y',visible=False);ii=np.arange(len(names));ax.barh(ii,vals,color=colors,height=.57)
 ax.set_yticks(ii,names);ax.invert_yaxis()
 m=max(vals);ax.set_xlim(0,m*extra)
 for j,v in enumerate(vals):ax.text(v+.018*m,j,fmt.format(v),va='center',fontsize=9.8)
def key(ax):ax.legend(ncol=3,loc='upper left',columnspacing=1,handlelength=1.6)
ax=axes(h=3.25);ax.grid(axis='y',visible=False)
ax.axvspan(-2,2,facecolor='#e7eff2');ax.axvline(0,color=gray,lw=1.2)
for j,(lo,x,hi) in enumerate([(r['low'],r['points'],r['high']) for r in contrasts]+[(R['primary']['interval'][0],R['primary']['mean'],R['primary']['interval'][1])]):
 c=blue if j!=5 else teal
 ax.plot([lo,hi],[j,j],color=c,lw=2.4);ax.scatter(x,j,color=c,marker='o' if j!=5 else 'D',zorder=5,s=55)
 ax.text(8.5,j,f'{x:+.2f}   [{lo:+.2f}, {hi:+.2f}]',va='center',weight='bold' if j==5 else 'normal',fontsize=9.8)
ax.set_yticks(range(6),[str(s) for s in S]+['Combined']);ax.set_xlim(-4,13.4);ax.set_ylim(5.65,-.65);ax.set_xticks(range(-4,9,2))
ax.set_title('Strict success difference by paired training seed');ax.set_xlabel('F minus G   /   percentage points, 95% intervals');save(1)
aa=axes(2,4.05)
for ax,m,t in zip(aa,['success_pct','harm_pct'],['Strict success (%)','Any neighbor loss (%)']):
 f=np.array([x[m] for x in summary[::2]]);z=np.array([x[m] for x in summary[1::2]])
 for i,(a,b) in enumerate(zip(f,z)):
  ax.plot([a,b],[i,i],color='#9bafb9',lw=1.7)
 ax.grid(axis='y',visible=False);ax.scatter(f,range(11),marker='o',s=55,color=teal,label='Forced / K rate',zorder=5)
 ax.scatter(z,range(11),marker='|',color=orange,s=125,lw=2.2,label='Top half',zorder=6)
 ax.set_yticks(range(11),labels+['J1','J2','J18','J19','J20','JR']);ax.set_ylim(10.7,-1.9);ax.set_title(t)
 ax.set_xlim(0,22 if m=='success_pct' else 88);ax.legend(loc='upper left',ncol=2,handletextpad=.3,columnspacing=.7)
save(2)
aa=axes(2,3.35)
for ax,ds,keyx,t in zip(aa,[budgets,lines],['budget','edits'],['Matched harm budget','Matched coverage']):
 for a,lab,c in zip(codes,labels,pal):
  mat=np.array([[r['strict'] for r in ds if r['tag']==tag] for tag in tags(a)])
  xx=np.array([r[keyx] for r in ds if r['tag']==tags(a)[0]])
  ax.plot(xx if keyx=='budget' else xx/8,mat.mean(0),color=c,label=lab,ls='--' if a in 'PI' else '-')
 ax.set_xlabel('Harmful edits allowed per 800' if keyx=='budget' else 'Proposals applied (%)')
 ax.set_title(t);ax.set_ylim(0,140 if keyx=='budget' else 175);key(ax)
aa[0].set_ylabel('Mean strict successes per 800');save(3)
aa=axes(2,3.35);bintab=[]
for ax,k,t in zip(aa,['success','harm'],['Strict success','Any neighbor loss']):
 ax.plot([0,65],[0,65],color=gray,ls=':',lw=1.4)
 for a,c,m in zip('FG',[teal,orange],['o','s']):
  pts=[]
  for b in range(10):
   bins=[v for v in calibration if v['tag'] in tags(a) and v['kind']=='adjusted' and v['target']==k and v['bin']==b and v['n']]
   count=sum(x['n'] for x in bins)
   if count:
    pt=[sum(x['n']*x[f] for x in bins)*100/count for f in ['predicted','observed']]
    bintab.append(dict(arm=a,target=k,bin=b,n=count,forecast=pt[0],observed=pt[1]))
    if count>=10:pts.append(pt)
  ax.plot(*np.array(pts).T,marker=m,color=c,label=a,ms=6)
 ax.set(xlim=(0,62),ylim=(0,62),xlabel='Mean forecast (%)');ax.set_title(t);key(ax)
aa[0].set_ylabel('Observed frequency (%)');tab('reliability',bintab);save(4)
fig,aa=plt.subplots(2,1,figsize=(8.6,4.25),layout='constrained');support_table=[]
for ax,dim,t in zip(aa,[24,32],['Chosen layer   /   share of edits (%)','Selected channel block   /   inclusion rate (%)']):
 m=[]
 for a in codes:
  if dim==24:row=np.bincount(np.concatenate([W[z][:,0] for z in tags(a)]).astype(int),minlength=24)/40
  else:row=np.vstack([channels[z] for z in tags(a)]).mean(0)*100
  m.append(row);support_table.extend(dict(arm=a,kind='layer' if dim==24 else 'block',index=j,pct=x) for j,x in enumerate(row))
 ax.grid(False)
 im=ax.imshow(m,aspect='auto',cmap=LinearSegmentedColormap.from_list('sea',['#eff4f7','#69c4bc','#006f70','#152d50']),vmin=0)
 ax.set_yticks(range(5),labels);ax.set_xticks(range(dim));ax.tick_params(axis='x',labelsize=8.6);ax.set_title(t)
 fig.colorbar(im,ax=ax,fraction=.032,pad=.02)
tab('support',support_table);save(5)
aa=axes(2,3.25);mag=[]
for ax,k,t in zip(aa,[0,1],['Strict success (%)','Any neighbor loss (%)']):
 for a,col in zip('FG',pal):
  w=np.vstack([W[z] for z in tags(a)]);y=np.vstack([Y[z] for z in tags(a)])
  xx=[];yy=[]
  for j,idx in enumerate(np.array_split(w[:,2].argsort(kind='stable'),10)):
   xx.append(100*mean(w[idx,2]));yy.append(100*mean(y[idx,k]))
   if k==0:mag.append(dict(arm=a,decile=j+1,n=len(idx),relative_pct=xx[-1],strict=yy[-1],harm=100*mean(y[idx,1]),inputs=mean(w[idx,4]),changed=mean(w[idx,3])))
  ax.plot(xx,yy,marker='o' if a=='F' else 's',color=col,label=a)
 ax.set_title(t);ax.set_ylim(bottom=0);ax.set_xlabel('Relative update norm (%)');ax.legend(ncol=2)
tab('dose_response',mag);save(6)
def pairbar(ax,arr,lab,title):
 h=np.arange(len(lab))
 for i,(vals,c,a) in enumerate(zip(arr,pal,'FG')):
  ax.barh(h+i*.34,vals,height=.29,color=c,label=a)
  for j,z in enumerate(vals):ax.text(z+np.max(arr)*.018,j+i*.34,str(int(z)),fontsize=10,va='center',color=c,weight='bold')
 ax.set_yticks(h+.17,lab);ax.set_xlim(0,np.max(arr)*1.15);ax.set_ylim(len(lab)-.2,-.6);ax.grid(axis='y',visible=False);ax.set_title(title);ax.legend(loc='lower right',ncol=2)
ax=axes(h=3.05);pairbar(ax,[[r[k] for k in ['strict','source','paraphrase','both','behavior']] for r in [counts[1],counts[3]]],['Strict preference','Source prefix','Paraphrase prefix','Both prefixes','Strict generation'],'Outcomes per 900 edit attempts');save(7)
ax=axes(h=3.1);cats=['neither','old','one','repeat','both'];pairbar(ax,[[sum(r['category']==k for r in genrows if r['tag'].startswith(a)) for k in cats] for a in 'FG'],['Neither answer','Original only','One target prefix','Repetition','Two target prefixes'],'Why complete answer pairs failed   /   900 attempts per arm');save(8)
aa=axes(2,3.55);ll=['F','G','FT','LoRA','Rank one','Distributed']
for ax,key1,t in zip(aa,['median_timed_s','mean_entries'],['Median timed path (seconds)','Mean changed entries (millions)']):
 bars(ax,ll,[r[key1]/(1e6 if key1=='mean_entries' else 1) for r in edit],pal[:2]+[gray]*4,'{:.2f}',1.31);ax.set_title(t)
save(9)
aa=axes(2,2.95,[1,1.15]);bars(aa[0],['F layer','G layer','F action','G action'],[100*R['retrain'][k+'2101'][m]/800 for m in ['layer','action'] for k in 'FG'],pal[:2]*2,'{:.1f}%',1.43);aa[0].set_title('Retraining agreement (%)')
bars(aa[1],['Before','After','Update'],[sum(t[m] for t in old) for m in ['before','after','change']],blue,'{:.0f}',1.23)
aa[1].set_title('Historical replay matches / 240');save(10)
