from pathlib import Path
import csv,hashlib,json
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parents[1];rows=list(csv.DictReader((S/'ordinary/expected-results/unit07-intervals.csv').open()));fig,axs=plt.subplots(1,3,figsize=(10,3.8),sharex=True,sharey=True)
methods=['analytic_normal','percentile','basic','studentized','bca'];labels=['Normal','Percentile','Basic','Studentized','BCa'];colors=['#4d4d4d','#0072B2','#4d4d4d','#D55E00','#0072B2'];markers=['o','s','D','^','x']
for ax,scheme,title in zip(axs,['row','college_pooled','college_equal'],['Person resampling\nSelected-person mean','Whole colleges\nPooled selected-person ratio','Whole colleges\nEqual-college mean']):
 for j,(method,c,m) in enumerate(zip(methods,colors,markers)):
  r=next(x for x in rows if x['scheme']==scheme and x['method']==method);v,l,u=[float(r[k]) for k in ['estimate','lower','upper']];ax.plot([l,u],[j,j],color=c,lw=1.8);ax.plot(v,j,marker=m,color=c,ms=5)
 ax.set_title(title,fontsize=10);ax.set_xlabel('GPA points');ax.set_xlim(2.86,3.105);ax.grid(axis='x',color='#dddddd',lw=.6);ax.spines[['top','right']].set_visible(False)
axs[0].set_yticks(range(5),labels);axs[0].invert_yaxis();fig.tight_layout();p=S/'figures/unit07-resampling';fig.savefig(str(p)+'.png',dpi=250,bbox_inches='tight');fig.savefig(str(p)+'.svg',bbox_inches='tight');plt.close(fig)
q=Path(str(p)+'.svg');q.write_text('\n'.join(x.rstrip() for x in q.read_text().splitlines())+'\n')
Path(str(p)+'.json').write_text(json.dumps({'figure':7,'source':'ordinary/expected-results/unit07-intervals.csv','source_sha256':hashlib.sha256((S/'ordinary/expected-results/unit07-intervals.csv').read_bytes()).hexdigest(),'alt':'Working95percent grade-mean intervals under person, whole-college pooled-ratio and whole-college equal-mean resampling. Person intervals are narrower; the two college targets nearly coincide here, with differences across percentile, basic, studentized and BCa endpoints. No interval has been calibrated against hidden Tonmick truth.'},indent=2)+'\n')
