import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import squarify
from pathlib import Path
import os

data_dir = Path(__file__).parent / "data"
out_dir  = Path(__file__).parent / "output"
out_dir.mkdir(exist_ok=True)

vercom  = pd.read_csv(data_dir / "amcdata_vercom_V2.csv", encoding='latin-1')
info    = pd.read_csv(data_dir / "amcdata_agreement_info_V2.csv", encoding='latin-1')
weapons = pd.read_csv(data_dir / "amcdata_weapons_facilities_V2.csv", encoding='latin-1')

merged = vercom.merge(
    info[['agreement_id', 'title_short', 'year', 'laterality', 'nr_signatory_states']],
    on='agreement_id', how='left'
)

LABEL = {0: 'Party-on-Party', 1: 'Agreement-Established', 2: 'Utilized Body'}
PALETTE = {0: '#C0392B', 1: '#2980B9', 2: '#27AE60'}

merged['inspector_label']   = merged['verified_compliance_mechanism_inspector_type'].map(LABEL)
merged['laterality_label']  = merged['laterality'].map({1: 'Bilateral', 2: 'Multilateral'})
merged['decade']            = (merged['year'] // 10) * 10

def typology_group(t):
    if pd.isna(t): return 'Other'
    t = str(t).strip()
    if 'Challenged'  in t: return 'Challenge'
    if 'NTM'         in t: return 'NTM'
    if 'Elimination' in t or 'Conversion' in t: return 'Elimination / Conversion'
    if any(k in t for k in ['Possession', 'Use', 'Implementation', 'Test']): return 'Routine Monitoring'
    if any(k in t.lower() for k in ['exhibition', 'display', 'demonstration']): return 'Exhibition / Display'
    return 'Other'

merged['typology_group'] = merged['verified_compliance_mechanism_amc_typology'].apply(typology_group)
merged['lifecycle_elimination'] = merged['typology_group'].str.contains('Elimination', na=False).astype(int)

DARK  = '#0F1117'
GRID  = '#2A2D35'
TEXT  = '#DDDDDD'

def base_layout(title, h=520):
    return dict(
        title=dict(text=title, font=dict(size=16, color='white'), x=0.01),
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(color=TEXT, size=11),
        height=h,
        legend=dict(bgcolor='rgba(30,33,45,0.8)', bordercolor=GRID, borderwidth=1),
        margin=dict(l=60, r=40, t=70, b=60),
    )

def save_plotly(fig, name):
    fig.write_html(str(out_dir / f"{name}.html"), include_plotlyjs='cdn')
    fig.write_image(str(out_dir / f"{name}.png"), width=1400, height=800, scale=2)
    print(f"  [OK] {name}.html + {name}.png")

def save_mpl(fig, name):
    fig.savefig(str(out_dir / f"{name}.png"), dpi=200, bbox_inches='tight', facecolor=DARK)
    print(f"  [OK] {name}.png")

print("Generating figures into output/ ...\n")

# FIG 1 — Bilateral vs Multilateral × Inspector Type

ct_pct = pd.crosstab(merged['laterality_label'], merged['inspector_label'], normalize='index') * 100
ct_abs = pd.crosstab(merged['laterality_label'], merged['inspector_label'])

insp_order = ['Party-on-Party', 'Agreement-Established', 'Utilized Body']
colors_bar  = [PALETTE[0], PALETTE[1], PALETTE[2]]

fig1 = go.Figure()
for insp, col in zip(insp_order, colors_bar):
    vals = [ct_pct.loc[lat, insp] if insp in ct_pct.columns else 0
            for lat in ['Bilateral', 'Multilateral']]
    ns   = [ct_abs.loc[lat, insp] if insp in ct_abs.columns else 0
            for lat in ['Bilateral', 'Multilateral']]
    fig1.add_trace(go.Bar(
        name=insp,
        x=['Bilateral', 'Multilateral'],
        y=vals,
        marker_color=col,
        text=[f'{v:.1f}%<br>(n={n})' for v, n in zip(vals, ns)],
        textposition='inside',
        textfont=dict(size=13, color='white'),
        hovertemplate='%{x} · ' + insp + '<br>%{y:.1f}%  (n=%{customdata})<extra></extra>',
        customdata=ns,
    ))

fig1.update_layout(
    barmode='stack',
    **base_layout('Inspector Type Distribution — Bilateral vs. Multilateral Treaties<br>'
                  '<sup>χ²=25.51, p&lt;0.001  |  n=99 mechanisms</sup>'),
    yaxis=dict(title='Share of Mechanisms (%)', gridcolor=GRID, range=[0, 105]),
    xaxis=dict(title='Treaty Laterality'),
)
save_plotly(fig1, 'fig01_laterality_stacked')

# FIG 2 — Treaty Timeline

treaty_df = (
    merged.groupby('title_short')
    .agg(year=('year','first'), nr_sig=('nr_signatory_states','first'),
         n_mech=('agreement_id','count'),
         dom_type=('verified_compliance_mechanism_inspector_type', lambda x: x.mode()[0]),
         laterality=('laterality_label','first'))
    .reset_index()
    .dropna(subset=['year'])
)
treaty_df['nr_sig'] = pd.to_numeric(treaty_df['nr_sig'], errors='coerce')
treaty_df['color']  = treaty_df['dom_type'].map(PALETTE)
treaty_df['type_label'] = treaty_df['dom_type'].map(LABEL)

fig2 = go.Figure()
for t, label in LABEL.items():
    sub = treaty_df[treaty_df['dom_type'] == t]
    fig2.add_trace(go.Scatter(
        x=sub['year'], y=sub['title_short'],
        mode='markers',
        name=label,
        marker=dict(color=PALETTE[t], size=sub['n_mech']*5+6,
                    symbol=['circle' if l=='Bilateral' else 'square'
                            for l in sub['laterality']],
                    line=dict(width=0.8, color='white')),
        hovertemplate='<b>%{y}</b><br>Year: %{x}<br>Mechanisms: %{customdata}<extra></extra>',
        customdata=sub['n_mech'],
    ))

fig2.update_layout(
    **base_layout('Arms Control Treaties — Inspector Type Over Time<br>'
                  '<sup>Circle = Bilateral · Square = Multilateral · Size ∝ mechanism count</sup>', h=700),
    xaxis=dict(title='Year of Entry into Force', gridcolor=GRID),
    yaxis=dict(autorange='reversed', tickfont=dict(size=9)),
)
fig2.write_html(str(out_dir / 'fig02_timeline.html'), include_plotlyjs='cdn')
fig2.write_image(str(out_dir / 'fig02_timeline.png'), width=1400, height=1000, scale=2)
print("  [OK] fig02_timeline.html + fig02_timeline.png")

# FIG 3 — AMC Typology × Inspector Type Heatmap

row_order = ['Routine Monitoring', 'Challenge', 'NTM',
             'Elimination / Conversion', 'Exhibition / Display', 'Other']
col_order = ['Party-on-Party', 'Agreement-Established', 'Utilized Body']
typ_ct = pd.crosstab(merged['typology_group'], merged['inspector_label'])
typ_ct = typ_ct.reindex(index=row_order, columns=col_order, fill_value=0)

fig3 = go.Figure(go.Heatmap(
    z=typ_ct.values,
    x=typ_ct.columns.tolist(),
    y=typ_ct.index.tolist(),
    colorscale='YlOrRd',
    text=typ_ct.values,
    texttemplate='%{text}',
    textfont=dict(size=15, color='black'),
    hovertemplate='%{y} × %{x}<br>Count: %{z}<extra></extra>',
    colorbar=dict(title='Count (mechanisms)', tickfont=dict(color=TEXT)),
))
fig3.update_layout(
    **base_layout('AMC Mechanism Typology × Inspector Type'),
    xaxis=dict(title='Inspector Type'),
    yaxis=dict(title='AMC Typology Group'),
)
save_plotly(fig3, 'fig03_typology_heatmap')

# FIG 4 — Access Provisions

access_map = {
    'Area Access':     'verified_compliance_mechanism_area_access',
    'Facility Access': 'verified_compliance_mechanism_facility_access',
    'Item Access':     'verified_compliance_mechanism_item_access',
}
access_df = pd.DataFrame({
    lbl: merged.groupby('verified_compliance_mechanism_inspector_type')[col].mean() * 100
    for lbl, col in access_map.items()
}).T
access_df.columns = [LABEL[i] for i in sorted(LABEL)]

fig4 = go.Figure()
for t, label in LABEL.items():
    fig4.add_trace(go.Bar(
        name=label,
        x=access_df.index.tolist(),
        y=access_df[label],
        marker_color=PALETTE[t],
        text=[f'{v:.0f}%' for v in access_df[label]],
        textposition='outside',
        hovertemplate='%{x} · ' + label + '<br>%{y:.1f}%<extra></extra>',
    ))
fig4.update_layout(
    barmode='group',
    **base_layout('Inspection Access Provisions by Inspector Type'),
    yaxis=dict(title='Mechanisms with This Access (%)', gridcolor=GRID, range=[0, 85]),
    xaxis=dict(title='Access Level'),
)
save_plotly(fig4, 'fig04_access_provisions')

# FIG 5 — Waffle Chart (matplotlib only)

types = merged['verified_compliance_mechanism_inspector_type'].values
n_total, COLS, ROWS = len(types), 11, 9

fig5, ax = plt.subplots(figsize=(14, 7))
fig5.patch.set_facecolor(DARK); ax.set_facecolor(DARK)

for i, t in enumerate(types):
    row, col = i // COLS, i % COLS
    rect = FancyBboxPatch((col + 0.08, ROWS - 1 - row + 0.08), 0.84, 0.84,
                          boxstyle='round,pad=0.05',
                          facecolor=PALETTE[t], edgecolor=DARK, linewidth=1.2)
    ax.add_patch(rect)

ax.set_xlim(-0.2, COLS + 0.2); ax.set_ylim(-0.8, ROWS + 0.3)
ax.set_aspect('equal'); ax.axis('off')
ax.set_title('Every Square = One Verified Compliance Mechanism  (n = 99)',
             color='white', fontsize=14, fontweight='bold', pad=12, loc='left')

counts = pd.Series(types).value_counts().sort_index()
patches = [mpatches.Patch(color=PALETTE[t],
           label=f'{LABEL[t]}  —  {counts[t]} mechanisms ({counts[t]/n_total*100:.0f}%)')
           for t in [0, 1, 2]]
leg = ax.legend(handles=patches, loc='lower right', framealpha=0.85,
          facecolor='#1A1D27', edgecolor=GRID, fontsize=11, labelcolor=TEXT,
          title='Inspector Type', title_fontsize=12)
leg.get_title().set_color(TEXT)
plt.tight_layout()
save_mpl(fig5, 'fig05_waffle')
plt.close()

# FIG 6 — Radar / Spider Chart

dims = {
    'Area Access':        'verified_compliance_mechanism_area_access',
    'Facility Access':    'verified_compliance_mechanism_facility_access',
    'Item Access':        'verified_compliance_mechanism_item_access',
    'Possession Coverage':'verified_compliance_mechanism_possession',
    'General Coverage':   'verified_compliance_mechanism_general',
    'Challenge Rate':     None,
}

def radar_vals(t_val):
    sub = merged[merged['verified_compliance_mechanism_inspector_type'] == t_val]
    out = []
    for _, col in dims.items():
        if col:
            out.append(sub[col].mean() * 100)
        else:
            out.append(sub['typology_group'].str.contains('Challenge', na=False).mean() * 100)
    return out

categories = list(dims.keys())

fig6 = go.Figure()
for t, label in LABEL.items():
    vals = radar_vals(t)
    r, g, b = int(PALETTE[t][1:3],16), int(PALETTE[t][3:5],16), int(PALETTE[t][5:7],16)
    fig6.add_trace(go.Scatterpolar(
        r=vals + [vals[0]],
        theta=categories + [categories[0]],
        name=label,
        fill='toself',
        fillcolor=f"rgba({r},{g},{b},0.15)",
        line=dict(color=PALETTE[t], width=2.5),
        marker=dict(color=PALETTE[t], size=7),
        hovertemplate='<b>' + label + '</b><br>%{theta}: %{r:.1f}%<extra></extra>',
        opacity=0.9,
    ))

fig6.update_layout(
    **base_layout('Inspector Type Capability Fingerprints', h=580),
    polar=dict(
        bgcolor='#13161F',
        radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID,
                        tickfont=dict(size=9, color='#888888'), ticksuffix='%'),
        angularaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(size=11)),
    ),
)
save_plotly(fig6, 'fig06_radar')

# FIG 7 — Bubble Scatter: Year × Signatory Count

fig7 = go.Figure()
for t, label in LABEL.items():
    sub = treaty_df[treaty_df['dom_type'] == t].dropna(subset=['nr_sig'])
    fig7.add_trace(go.Scatter(
        x=sub['year'], y=sub['nr_sig'],
        mode='markers',
        name=label,
        marker=dict(
            color=PALETTE[t], size=sub['n_mech']*7+8,
            opacity=0.85, line=dict(color='white', width=0.7),
        ),
        hovertemplate='<b>%{customdata[0]}</b><br>Year: %{x}<br>Signatories: %{y}<br>Mechanisms: %{customdata[1]}<extra></extra>',
        customdata=list(zip(sub['title_short'], sub['n_mech'])),
    ))

fig7.update_layout(
    **base_layout('Coalition Size vs. Year — Which Treaties Use Institutional Inspectors?<br>'
                  '<sup>Bubble size ∝ number of verified compliance mechanisms</sup>', h=560),
    xaxis=dict(title='Year of Entry into Force', gridcolor=GRID),
    yaxis=dict(title='Number of Signatory States', gridcolor=GRID),
    shapes=[dict(type='line', x0=1958, x1=2016, y0=20, y1=20,
                 line=dict(color='#555555', width=1, dash='dot'))],
    annotations=[dict(x=1960, y=22, text='20-state threshold',
                      showarrow=False, font=dict(color='#666666', size=9))],
)
save_plotly(fig7, 'fig07_bubble_coalition')

# FIG 8 — Stacked Area: Inspector Type by Decade

dec_ct = pd.crosstab(merged['decade'], merged['verified_compliance_mechanism_inspector_type'])
dec_ct = dec_ct.reindex(sorted(dec_ct.index))

fig8 = go.Figure()
for t, label in LABEL.items():
    vals = dec_ct[t].values if t in dec_ct.columns else np.zeros(len(dec_ct))
    r, g, b = int(PALETTE[t][1:3],16), int(PALETTE[t][3:5],16), int(PALETTE[t][5:7],16)
    fig8.add_trace(go.Scatter(
        x=dec_ct.index.tolist(),
        y=vals,
        name=label,
        stackgroup='one',
        fillcolor=f"rgba({r},{g},{b},0.82)",
        line=dict(color=PALETTE[t], width=1.8),
        mode='lines',
        hovertemplate='%{x}s · ' + label + '<br>%{y} mechanisms<extra></extra>',
    ))

fig8.update_layout(
    **base_layout('Historical Evolution of Inspector Types by Decade'),
    xaxis=dict(title='Decade', tickvals=dec_ct.index.tolist(),
               ticktext=[f'{int(d)}s' for d in dec_ct.index], gridcolor=GRID),
    yaxis=dict(title='No. of Verified Compliance Mechanisms', gridcolor=GRID),
    annotations=[dict(x=1993, y=53, text='1990s — institutional peak<br>(CWC, CTBT, Ottawa)',
                      showarrow=True, arrowhead=2, arrowcolor='#AAAAAA',
                      font=dict(color='#CCCCCC', size=10),
                      ax=-70, ay=-30)],
)
save_plotly(fig8, 'fig08_decade_area')

# FIG 9 — Diverging Bar: Bilateral vs Multilateral Metrics

bil = merged[merged['laterality'] == 1]
mul = merged[merged['laterality'] == 2]

metrics_list = [
    ('Party-on-Party Inspectors', 95.1, 52.6),
    ('Institutional Inspectors', 4.9, 47.4),
    ('NTM Clauses', bil['ntm_interferene'].mean()*100, mul['ntm_interferene'].mean()*100),
    ('Area-Level Access', bil['verified_compliance_mechanism_area_access'].mean()*100,
                          mul['verified_compliance_mechanism_area_access'].mean()*100),
    ('Challenge Inspection', bil['typology_group'].str.contains('Challenge',na=False).mean()*100,
                             mul['typology_group'].str.contains('Challenge',na=False).mean()*100),
    ('Item-Level Access', bil['verified_compliance_mechanism_item_access'].mean()*100,
                          mul['verified_compliance_mechanism_item_access'].mean()*100),
]

labels_m = [m[0] for m in metrics_list]
bil_vals  = [-m[1] for m in metrics_list]
mul_vals  = [m[2]  for m in metrics_list]

fig9 = go.Figure()
fig9.add_trace(go.Bar(
    name='Bilateral', y=labels_m, x=bil_vals, orientation='h',
    marker_color='#E67E22', opacity=0.88,
    text=[f'{abs(v):.0f}%' for v in bil_vals], textposition='inside',
    textfont=dict(color='white', size=11),
    hovertemplate='Bilateral · %{y}<br>%{customdata:.1f}%<extra></extra>',
    customdata=[abs(v) for v in bil_vals],
))
fig9.add_trace(go.Bar(
    name='Multilateral', y=labels_m, x=mul_vals, orientation='h',
    marker_color='#8E44AD', opacity=0.88,
    text=[f'{v:.0f}%' for v in mul_vals], textposition='inside',
    textfont=dict(color='white', size=11),
    hovertemplate='Multilateral · %{y}<br>%{x:.1f}%<extra></extra>',
))
fig9.update_layout(
    barmode='overlay',
    **base_layout('Bilateral vs. Multilateral — Six Verification Metrics', h=480),
    xaxis=dict(title='← Bilateral (%)  |  Multilateral (%) →', gridcolor=GRID,
               range=[-110, 110], tickvals=[-100,-75,-50,-25,0,25,50,75,100],
               ticktext=['100%','75%','50%','25%','0','25%','50%','75%','100%']),
    yaxis=dict(title=''),
    shapes=[dict(type='line', x0=0, x1=0, y0=-0.5, y1=5.5,
                 line=dict(color='#AAAAAA', width=1.5))],
)
save_plotly(fig9, 'fig09_diverging_bilateral')

# FIG 10 — Treemap: Laterality → Inspector Type → Treaty

hier = (
    merged.groupby(['laterality_label',
                    'verified_compliance_mechanism_inspector_type',
                    'title_short'])
    .size().reset_index(name='count')
)
hier['title_short'] = hier['title_short'].fillna('Unknown')
hier['inspector_label'] = hier['verified_compliance_mechanism_inspector_type'].map(LABEL)
hier['color_val'] = hier['verified_compliance_mechanism_inspector_type'].astype(float)

fig10 = px.treemap(
    hier,
    path=[px.Constant('All'), 'laterality_label', 'inspector_label', 'title_short'],
    values='count',
    color='color_val',
    color_continuous_scale=[(0,'#C0392B'), (0.5,'#2980B9'), (1,'#27AE60')],
    hover_data={'count': True},
    title='Mechanisms by Laterality → Inspector Type → Treaty',
)
fig10.update_layout(
    paper_bgcolor=DARK, plot_bgcolor=DARK,
    font=dict(color=TEXT), height=600,
    margin=dict(l=10, r=10, t=60, b=10),
    coloraxis_showscale=False,
)
fig10.update_traces(textfont=dict(size=12))
save_plotly(fig10, 'fig10_treemap')

# FIG 11 — Lifecycle Heatmap

lc_map = {
    'Possession':   'verified_compliance_mechanism_possession',
    'Use':          'verified_compliance_mechanism_use',
    'General':      'verified_compliance_mechanism_general',
    'Testing':      'verified_compliance_mechanism_testing',
    'Production':   'verified_compliance_mechanism_production',
    'Elimination':  'lifecycle_elimination',
}

hm_data = {
    LABEL[t]: [merged[merged['verified_compliance_mechanism_inspector_type']==t][col].mean()*100
               for col in lc_map.values()]
    for t in [0, 1, 2]
}
hm_df = pd.DataFrame(hm_data, index=list(lc_map.keys()))

fig11 = go.Figure(go.Heatmap(
    z=hm_df.values,
    x=hm_df.columns.tolist(),
    y=hm_df.index.tolist(),
    colorscale='Blues',
    text=np.round(hm_df.values, 1),
    texttemplate='%{text}%',
    textfont=dict(size=14, color='black'),
    hovertemplate='%{y} · %{x}<br>%{z:.1f}%<extra></extra>',
    colorbar=dict(title='Coverage (%)', tickfont=dict(color=TEXT)),
))
fig11.update_layout(
    **base_layout('Weapon Lifecycle Coverage by Inspector Type (% of mechanisms)'),
    xaxis=dict(title='Inspector Type'),
    yaxis=dict(title='Lifecycle Stage'),
)
save_plotly(fig11, 'fig11_lifecycle_heatmap')

# FIG 12 — Mechanism Category Grouped Bar

cat_labels = {0:'NTM', 1:'Observation', 2:'Aerial', 3:'Exhibition', 5:'On-site Inspection', 6:'Monitoring', 7:'Other'}
cat_ct = pd.crosstab(merged['verified_compliance_mechanism_category'],
                     merged['verified_compliance_mechanism_inspector_type'])
cats_present = sorted([c for c in cat_ct.index if c in cat_labels])

fig12 = go.Figure()
for t, label in LABEL.items():
    vals = [cat_ct.loc[c, t] if t in cat_ct.columns and c in cat_ct.index else 0
            for c in cats_present]
    fig12.add_trace(go.Bar(
        name=label, x=[cat_labels[c] for c in cats_present], y=vals,
        marker_color=PALETTE[t], opacity=0.87,
        text=vals, textposition='outside',
        hovertemplate='%{x} · ' + label + '<br>%{y} mechanisms<extra></extra>',
    ))
fig12.update_layout(
    barmode='group',
    **base_layout('Inspection Modality (Mechanism Category) by Inspector Type'),
    yaxis=dict(title='No. of Mechanisms', gridcolor=GRID),
    xaxis=dict(title='Mechanism Category'),
)
save_plotly(fig12, 'fig12_mechanism_category')

# FIG 13 — Signatory Count Violin

sig_data = merged[['verified_compliance_mechanism_inspector_type', 'nr_signatory_states']].copy()
sig_data['nr_signatory_states'] = pd.to_numeric(sig_data['nr_signatory_states'], errors='coerce')
sig_data = sig_data.dropna()
sig_data['type_label'] = sig_data['verified_compliance_mechanism_inspector_type'].map(LABEL)

fig13 = go.Figure()
for t, label in LABEL.items():
    sub = sig_data[sig_data['verified_compliance_mechanism_inspector_type'] == t]['nr_signatory_states']
    r, g, b = int(PALETTE[t][1:3],16), int(PALETTE[t][3:5],16), int(PALETTE[t][5:7],16)
    fig13.add_trace(go.Violin(
        y=sub, name=label, box_visible=True,
        meanline_visible=True, points='all',
        jitter=0.3, pointpos=-0.8,
        line_color=PALETTE[t],
        fillcolor=f"rgba({r},{g},{b},0.3)",
        marker=dict(color=PALETTE[t], size=5, opacity=0.7),
        hovertemplate=label + '<br>%{y} signatories<extra></extra>',
    ))
fig13.update_layout(
    **base_layout('Coalition Size Distribution by Inspector Type<br>'
                  '<sup>Larger coalitions correlate strongly with institutional inspectors</sup>'),
    yaxis=dict(title='No. of Signatory States', gridcolor=GRID),
    xaxis=dict(title='Inspector Type'),
    violinmode='group',
)
save_plotly(fig13, 'fig13_violin_signatories')

# FIG 14 — OPCW vs IAEA Operational Benchmark

benchmarks = [
    ('Annual\nActivities', 229, 3040),
    ('States\nParties', 193, 183),
    ('Staff\n(Total)', 500, 870),
    ('Budget\n(€ M)', 78, 483),
    ('Inspector-Days\n(est.)', 1000, 14000),
]

fig14_mpl, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=False)
fig14_mpl.patch.set_facecolor(DARK)
fig14_mpl.suptitle('Operational Scale: OPCW (Established) vs. IAEA (Utilized)',
                   color='white', fontsize=15, fontweight='bold', y=0.98)

for ax, (metric, opcw_val, iaea_val) in zip(axes, benchmarks):
    ax.set_facecolor(DARK)
    bars = ax.bar(['IAEA', 'OPCW'], [iaea_val, opcw_val],
                  color=[PALETTE[2], PALETTE[1]], edgecolor='none', width=0.6)
    ax.bar_label(bars, labels=[f'{iaea_val:,}', f'{opcw_val:,}'],
                 color='white', fontsize=10, fontweight='bold', padding=4)
    ax.set_title(metric, color=TEXT, fontsize=10, pad=8)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

leg_patches = [mpatches.Patch(color=PALETTE[2], label='IAEA (Utilized Body)'),
               mpatches.Patch(color=PALETTE[1], label='OPCW (Established Body)')]
fig14_mpl.legend(handles=leg_patches, loc='lower center', ncol=2,
                 fontsize=10, labelcolor=TEXT, facecolor='#1A1D27',
                 edgecolor=GRID, framealpha=0.9)
plt.tight_layout(rect=[0, 0.06, 1, 0.93])
save_mpl(fig14_mpl, 'fig14_opcw_iaea_benchmark')
plt.close()

# Summary Dashboard — Key Metrics

from scipy import stats as sp_stats
ct_raw = pd.crosstab(merged['laterality'], merged['verified_compliance_mechanism_inspector_type'])
chi2, p_val, _, _ = sp_stats.chi2_contingency(ct_raw)

summary = go.Figure()
kpis = [
    ('Total Mechanisms', '99', ''),
    ('Party-on-Party', '78.8%', 'of all mechanisms'),
    ('Bilateral → Type 0', '95.1%', '58 of 61 mechanisms'),
    ('Multilateral → Institutional', '47.4%', '18 of 38 mechanisms'),
    ('NTM Exclusivity', '100%', 'Type 0 only'),
    ('Challenge Overrep.', '3.3×', 'institutional vs base rate'),
    ('χ² Statistic', f'{chi2:.1f}', f'p = {p_val:.2e}'),
    ('OPCW Challenges', '0', 'since 1997 entry into force'),
]

for idx, (label, value, sub) in enumerate(kpis):
    col = idx % 4
    row = idx // 4
    summary.add_annotation(
        x=col/3.6 + 0.07, y=1 - row * 0.52,
        text=f'<b><span style="font-size:26px">{value}</span></b><br>'
             f'<span style="font-size:12px; color:#888888">{label}</span><br>'
             f'<span style="font-size:10px; color:#666666">{sub}</span>',
        showarrow=False, align='center',
        bgcolor='#1A1D27', bordercolor=GRID, borderwidth=1,
        borderpad=14,
        font=dict(color=TEXT),
        xref='paper', yref='paper',
        xanchor='center', yanchor='middle',
    )

summary.update_layout(
    paper_bgcolor=DARK, plot_bgcolor=DARK,
    height=260,
    title=dict(text='Key Findings — AMC Challenge 9: Inspector Types',
               font=dict(size=15, color='white'), x=0.01),
    margin=dict(l=20, r=20, t=55, b=20),
    xaxis=dict(visible=False), yaxis=dict(visible=False),
)
save_plotly(summary, 'fig15_summary_dashboard')

print(f"\nDone! {len(list(out_dir.glob('*.png')))} PNGs + {len(list(out_dir.glob('*.html')))} HTMLs saved to output/")
