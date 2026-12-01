from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'figures'
OUT.mkdir(parents=True,exist_ok=True)

def box(ax,x,y,w,h,text,fs=10):
    ax.add_patch(plt.Rectangle((x,y),w,h,fill=False,linewidth=1.5))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,wrap=True)

def arrow(ax,x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.4))

def save(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=220,bbox_inches='tight');plt.close(fig)

# 3.1
fig,ax=plt.subplots(figsize=(11,4.8));ax.axis('off')
items=[('Raw public\nATIS/SNIPS',.02),('Leakage-controlled\nsplits + hashes',.19),('Sparse and\nTransformer models',.38),('DMAIC-guided\ninterventions',.57),('Locked-test\nevaluation',.75),('Drift monitoring\nand SPC',.89)]
widths=[.13,.15,.15,.15,.11,.10]
for (label,x),w in zip(items,widths):box(ax,x,.37,w,.28,label,9.5)
for i in range(len(items)-1):arrow(ax,items[i][1]+widths[i],.51,items[i+1][1]-.008,.51)
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Executed computational workflow',fontsize=13)
save(fig,'figure_3_1_executed_workflow.png')

# 3.2
fig,ax=plt.subplots(figsize=(10,5.5));ax.axis('off')
box(ax,.05,.68,.25,.18,'Raw benchmark files',11);box(ax,.38,.68,.25,.18,'Deduplication and\nconflict removal',11);box(ax,.70,.68,.25,.18,'Locked split files\nwith SHA-256 hashes',11)
arrow(ax,.30,.77,.38,.77);arrow(ax,.63,.77,.70,.77)
box(ax,.12,.28,.20,.18,'Training\nmodel fitting',10);box(ax,.40,.28,.20,.18,'Validation\nearly stopping, fusion,\ncalibration, intervention',10);box(ax,.68,.28,.20,.18,'Test\none-way final evaluation',10)
arrow(ax,.22,.68,.22,.46);arrow(ax,.50,.68,.50,.46);arrow(ax,.78,.68,.78,.46)
ax.text(.50,.12,'No test labels enter model selection, error-driven improvement, calibration fitting, or drift-lambda selection.',ha='center',fontsize=10.5,bbox=dict(boxstyle='round,pad=.5',fill=False))
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Data governance and leakage firewall',fontsize=13)
save(fig,'figure_3_2_data_governance.png')

# 3.3
fig,ax=plt.subplots(figsize=(11,6));ax.axis('off')
box(ax,.04,.62,.26,.20,'Sparse teacher\nword 1–2 grams + character 3–5 grams\nlinear hinge classifier',10)
box(ax,.04,.20,.26,.20,'Compact Transformer student\nSentencePiece BPE + positional embeddings\n2 encoder layers + classification head',10)
box(ax,.39,.42,.22,.20,'Validation-only gate\nselect fusion weight λ\nby macro-F1 then accuracy',10)
box(ax,.70,.42,.25,.20,'Final hybrid score\n(1−λ)·standardized teacher\n+ λ·standardized Transformer',10)
arrow(ax,.30,.72,.39,.55);arrow(ax,.30,.30,.39,.49);arrow(ax,.61,.52,.70,.52)
ax.text(.17,.49,'Knowledge distillation\n(optional profile)',ha='center',va='center',fontsize=9)
arrow(ax,.17,.61,.17,.41)
ax.text(.50,.24,'Temperature selected on validation data; locked test probabilities are evaluated once.',ha='center',fontsize=10,bbox=dict(boxstyle='round,pad=.4',fill=False))
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Executed hybrid intent-detection architecture',fontsize=13)
save(fig,'figure_3_3_hybrid_architecture.png')

# 3.4 DMAIC
fig,ax=plt.subplots(figsize=(11,5.8));ax.axis('off')
labels=[('DEFINE','Defect, opportunity, CTQs,\nresearch boundaries'),('MEASURE','Baseline accuracy, macro-F1,\nDPMO, Sigma, calibration'),('ANALYZE','Confusion-pair Pareto,\nclass imbalance, validation errors'),('IMPROVE','Distillation, class weighting,\ntraining-only token masking, fusion'),('CONTROL','Deterministic drift, robust gate,\np-chart and retraining signals')]
xs=[.02,.215,.41,.605,.80]
for (head,text),x in zip(labels,xs):
 box(ax,x,.38,.17,.28,head+'\n\n'+text,9.4)
for i in range(4):arrow(ax,xs[i]+.17,.52,xs[i+1]-.008,.52)
arrow(ax,.885,.34,.105,.34);ax.text(.50,.27,'Evidence and monitoring feedback return to the next controlled improvement cycle',ha='center',fontsize=10)
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Operational mapping of DMAIC to intent detection',fontsize=13)
save(fig,'figure_3_4_dmaic_mapping.png')

# 3.5 matrix
fig,ax=plt.subplots(figsize=(10.5,5.5));ax.axis('off')
box(ax,.05,.65,.22,.18,'2 datasets\nATIS and SNIPS',11);box(ax,.39,.65,.22,.18,'10 paired seeds\n13–197',11);box(ax,.73,.65,.22,.18,'3 Transformer profiles\nstandard, distilled, full DMAIC',10)
box(ax,.19,.27,.25,.18,'60 Transformer-profile runs\n(2 × 10 × 3)',11);box(ax,.56,.27,.25,.18,'20 word-baseline runs\nand 20 drift evaluations',11)
arrow(ax,.16,.65,.30,.45);arrow(ax,.50,.65,.36,.45);arrow(ax,.84,.65,.43,.45);arrow(ax,.16,.65,.63,.45);arrow(ax,.50,.65,.68,.45);arrow(ax,.84,.65,.75,.45)
ax.text(.50,.10,'Each test run stores predictions, metrics, training history, model state, configuration, and data hashes.',ha='center',fontsize=10.5,bbox=dict(boxstyle='round,pad=.5',fill=False))
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Executed experimental matrix',fontsize=13)
save(fig,'figure_3_5_experimental_matrix.png')

# 3.6 drift
fig,ax=plt.subplots(figsize=(11,5.5));ax.axis('off')
box(ax,.04,.62,.20,.18,'Clean validation\nand test utterances',10);box(ax,.31,.62,.23,.18,'Deterministic lexical,\ncharacter, and contextual\ntransformations',10);box(ax,.62,.62,.16,.18,'Mild 0.15\nModerate 0.30\nSevere 0.50',10);box(ax,.84,.62,.12,.18,'Ordered\nstream',10)
for a,b in [(.24,.31),(.54,.62),(.78,.84)]:arrow(ax,a,.71,b,.71)
box(ax,.12,.24,.22,.18,'Robust validation gate\nclean non-inferiority tolerance\n+ mild-drift macro-F1',10);box(ax,.42,.24,.22,.18,'Batch defects\n50 decisions per subgroup',10);box(ax,.72,.24,.20,.18,'p-chart\nclean-reference center line\nand 3σ limits',10)
arrow(ax,.73,.62,.23,.42);arrow(ax,.34,.33,.42,.33);arrow(ax,.64,.33,.72,.33)
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Concept-drift simulation and statistical process control',fontsize=13)
save(fig,'figure_3_6_drift_control.png')

# 3.7 reproducibility
fig,ax=plt.subplots(figsize=(10.5,5.5));ax.axis('off')
items=[('Raw + processed data\nwith hashes',.05,.66),('Executable source code\nand fixed seeds',.39,.66),('Run-level predictions,\nmetrics, histories, models',.73,.66),('Automated integrity\nand metric-recomputation tests',.22,.25),('Chapter tables and figures\ngenerated from CSV outputs',.57,.25)]
for text,x,y in items:box(ax,x,y,.22,.18,text,10)
arrow(ax,.27,.75,.39,.75);arrow(ax,.61,.75,.73,.75);arrow(ax,.84,.66,.33,.43);arrow(ax,.44,.34,.57,.34)
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('Reproducibility and audit trail',fontsize=13)
save(fig,'figure_3_7_reproducibility.png')
