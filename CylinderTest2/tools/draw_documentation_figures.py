"""Original conceptual figures and reported metrics; no experimental image synthesis."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, FancyArrowPatch
OUT=Path(__file__).resolve().parents[1]/'docs/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
navy='#18334c'; teal='#087e83'; blue='#2866b1'; red='#c84352'; muted='#566a7b'; pale='#eef4f7'
def save(fig,name):
    fig.savefig(OUT/name,dpi=180,bbox_inches='tight',pad_inches=.22); plt.close(fig)
def block(ax,x,y,w,h,title,body,color=navy):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.06',facecolor=pale,edgecolor=color,linewidth=1.5))
    ax.text(x+.14,y+h-.23,title,fontsize=13.2,weight='bold',color=color,va='top')
    ax.text(x+.14,y+h-.64,body,fontsize=10.6,color=navy,va='top',linespacing=1.35)
def arrow(ax,x,y,u,v):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=15,color=muted,lw=1.6))
fig,ax=plt.subplots(figsize=(13,5.6)); ax.set(xlim=(0,12.6),ylim=(0,4.7)); ax.axis('off')
ax.text(0,4.53,'CylinderTest2 | Pose-estimation experiments',fontsize=22,weight='bold',color=navy,va='top')
for i,(title,body) in enumerate([
('DLC baseline','Snapshot 6200\nA1: short fine-tuning\nA2: animal ROI'),
('Lightning Pose','C1a–e: supervised\nResNet / AP10K\nResolution variants'),
('Mouse-specific','M2a: MouseViT 768\nM2a-S: subset control\nM3a: temporal context'),
('Final 40k runs','M4b: 2 landmarks\nM4d: 9 landmarks\nM4c: 17 landmarks')]):
    x=.1+i*3.13; block(ax,x,2.1,2.85,1.8,title,body)
    if i<3: arrow(ax,x+2.86,3,x+3.1,3)
block(ax,2.1,.08,8.35,1.35,'CP15 | M2a selected for behavioral development','Shared validation images + two continuous video reviews;\nno proven independent behavioral superiority.',teal)
arrow(ax,10.9,2.05,9.5,1.46)
save(fig,'01_experiment_overview.png')

models=['M2a','M4b','M4d','M4c']; L=np.array([17.879961,13.613888,15.507303,18.309615]); R=np.array([19.303587,19.298587,19.381901,19.343798]); nL=np.array([136,136,137,136]); nR=np.array([132,133,134,135]); pooled=np.sqrt((nL*L**2+nR*R**2)/(nL+nR))
fig,axs=plt.subplots(1,2,figsize=(12,5.0),gridspec_kw={'width_ratios':[1.15,1]}); fig.suptitle('CP15 | Final pose comparison',fontsize=21,weight='bold',color=navy,x=.055,ha='left')
x=np.arange(4); ax=axs[0]; ax.bar(x-.17,L,.34,color=blue,label='Left'); ax.bar(x+.17,R,.34,color=red,label='Right'); ax.set_xticks(x,models); ax.set_ylim(0,23); ax.set_ylabel('RMSE (pixels)'); ax.set_title('Accepted detections (likelihood ≥ 0.5)',loc='left',fontsize=12,pad=30); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
for i,p in enumerate(pooled):ax.text(i,21.3,f'{p:.2f}',ha='center',fontsize=10,color=muted)
ax=axs[1]; correct=np.array([253,256,256,255])/272*100; cov=(nL+nR)/272*100; ax.bar(x-.17,correct,.34,color=teal,label='Within 25 px'); ax.bar(x+.17,cov,.34,color='#a3bfce',label='Coverage'); ax.set_ylim(0,110); ax.set_xticks(x,models); ax.set_ylabel('% of annotated paws'); ax.set_title('All 272 annotated paw positions',loc='left',fontsize=12,pad=30); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
for i,c in enumerate(correct):ax.text(i-.17,c+1,f'{c:.1f}',ha='center',fontsize=9)
fig.text(.055,.015,'Numbers above L/R bars: pooled RMSE. 147 shared validation images; legacy labels contain observed errors.',fontsize=10,color=muted)
fig.tight_layout(rect=(0,.06,1,.91)); save(fig,'02_final_pose_metrics.png')

fig,axs=plt.subplots(1,3,figsize=(12,4.5)); fig.suptitle('Illustrative failure modes seen during video review',fontsize=20,weight='bold',color=navy,x=.035,ha='left')
for ax,title,sub in zip(axs,['Identity switch','Duplicate localization','Intermittent loss'],['Occlusion can reverse L/R labels.','Two labels may target one paw.','A visible paw may disappear briefly.']):
    ax.set(xlim=(0,4),ylim=(-.5,4)); ax.set_aspect('equal'); ax.axis('off')
    ax.plot([.7,.7],[.7,3.55],color='#afc4ce',lw=2); ax.plot([3.3,3.3],[.7,3.55],color='#afc4ce',lw=2)
    for yy in [.7,3.55]:ax.add_patch(Ellipse((2,yy),2.6,.65,fill=False,edgecolor='#afc4ce',lw=2))
    ax.add_patch(Ellipse((2,1.95),1.01,2.25,angle=-12,facecolor='#52636d',edgecolor=navy)); ax.add_patch(Ellipse((2.19,3.02),.62,.63,facecolor='#52636d',edgecolor=navy))
    ax.plot([1.54,1.05],[2.5,2.68],lw=6,color='#52636d',solid_capstyle='round'); ax.plot([2.51,2.99],[2.38,2.64],lw=6,color='#52636d',solid_capstyle='round')
    ax.text(2,.10,title,ha='center',weight='bold',color=navy,fontsize=13); ax.text(2,-.22,sub,ha='center',color=muted,fontsize=10)
def mark(ax,x,y,c,label):
    ax.add_patch(Circle((x,y),.14,facecolor=c,edgecolor='white',lw=1.8,zorder=5)); ax.text(x,y+.22,label,weight='bold',color=c,ha='center')
mark(axs[0],1.05,2.68,red,'R'); mark(axs[0],2.99,2.64,blue,'L')
mark(axs[1],1.05,2.68,blue,'L'); mark(axs[1],1.25,2.65,red,'R')
mark(axs[2],2.99,2.64,red,'R'); axs[2].add_patch(Circle((1.05,2.68),.16,fill=False,edgecolor=blue,linestyle='--',lw=2)); axs[2].text(1.05,2.98,'L ?',weight='bold',color=blue,ha='center')
fig.text(.035,.025,'Conceptual drawings, not experimental images or manually verified coordinate annotations. Blue = anatomical L; red = anatomical R.',fontsize=10,color=muted)
fig.tight_layout(rect=(0,.08,1,.88));save(fig,'03_tracking_failure_modes.png')

fig,ax=plt.subplots(figsize=(11,6.6)); ax.set(xlim=(0,10.6),ylim=(0,6.6)); ax.axis('off')
ax.text(.05,6.48,'CP16 | Behavioral detection roadmap',weight='bold',fontsize=22,color=navy,va='top')
block(ax,.1,4.55,4.95,1.22,'Camera 1','Continuous synchronized recording')
block(ax,5.55,4.55,4.95,1.22,'Camera 2','Continuous synchronized recording')
arrow(ax,2.55,4.5,4.1,4.12);arrow(ax,8,4.5,6.5,4.12)
block(ax,2.1,2.95,6.5,1.13,'M2a | raw 17-landmark predictions','Retain coordinates, likelihood and camera/frame provenance',teal)
arrow(ax,3.3,2.9,2.55,2.62);arrow(ax,7.3,2.9,8,2.62)
block(ax,.1,1.48,4.95,1.13,'Dynamic tracking','Identity, confidence, occlusions, motion')
block(ax,5.55,1.48,4.95,1.13,'Static geometry','Validated per-view cylinder calibration')
arrow(ax,2.55,1.43,4.1,1.19);arrow(ax,8,1.43,6.5,1.19)
block(ax,1.3,.02,8,1.14,'RF baseline → retrained classifier → event validation','First contact, L/R/bilateral state, dragging; independent manual ratings',teal)
fig.text(.025,.01,'Planned work, not completed or validated.',color=muted,fontsize=10)
save(fig,'04_behavioral_roadmap.png')
