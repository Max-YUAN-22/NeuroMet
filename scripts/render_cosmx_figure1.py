"""Render the NeuroMet Figure 1 PDF and PNG from the pilot result tables."""

import argparse
from pathlib import Path
import io
import re
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

from run_cosmx_neuromet_pilot import late_distances, path_for, read_csv

INK = '#192737'
SLATE = '#506071'
GRID = '#dce4e9'
PALE = '#f4f7f9'
TEAL = '#1c777b'
AMBER = '#b55731'
FAR = '#5da4b5'
NEAR = '#e9a14f'
SEED = '#b64a35'
MICE = ['#1f687f', '#749765', '#af592f', '#77598a']

def render_figure(data, results, output):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'axes.linewidth': .55, 'axes.edgecolor': SLATE, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': SLATE, 'ytick.color': SLATE,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })

    fig = plt.figure(figsize=(185/25.4, 152/25.4), facecolor='white')


    def txt(x, y, value, size=7.2, color=INK, **kwargs):
        fig.text(x, y, value, fontsize=size, color=color, va='center', **kwargs)


    def head(letter, title, x, y):
        txt(x, y, letter, 12, fontweight='bold')
        txt(x + .030, y, title, 9, fontweight='bold')


    def rule(y):
        fig.add_artist(Line2D([.050, .953], [y, y], transform=fig.transFigure,
                              lw=.65, color=GRID, zorder=1))


    def card(x, y, width, height, face=PALE, edge=GRID):
        fig.add_artist(Rectangle((x,y),width,height,linewidth=.55,
                                 edgecolor=edge,facecolor=face,transform=fig.transFigure,zorder=-1))


    def arrow(start, end):
        fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure,
                                      arrowstyle='-|>', color='#7a8b98',
                                      linewidth=.75, mutation_scale=8))


    def axes(pos):
        ax=fig.add_axes(pos)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(width=.48, length=2.2, pad=2)
        ax.set_axisbelow(True)
        return ax


    def example_field():
        near_far = pd.read_csv(results/'gse263791-pilot-field-contrasts.csv')
        choices = near_far[near_far['Cell type'].eq('Astrocytes')].copy()
        choices['balance'] = choices[['Near n','Far n']].min(axis=1)
        pick = choices.sort_values(['balance','Capture','Field'],
                                   ascending=[False,True,True]).iloc[0]
        accession, fov = str(pick.Capture), int(pick.Field)
        path=path_for(data,accession,'metadata_file.csv.gz')
        meta=read_csv(path)
        cells=meta[meta.fov == fov].copy()
        cutoff=max(cells['Mean.BetaAmyloid'].quantile(.9),meta['Mean.BetaAmyloid'].quantile(.8))
        dist, high, n_seeds=late_distances(cells,cutoff)
        if not n_seeds:
            raise ValueError('The selected field has no Aβ anchors')
        near=(dist>2)&(dist<=35)&~high
        far=(dist>=55)&(dist<=120)&~high
        with tarfile.open(path_for(data,accession,'CellComposite.tar.gz'),'r:gz') as archive:
            member=next(m for m in archive if re.search(rf'CellComposite_F0*{fov}\.jpg$',m.name))
            raw=Image.open(io.BytesIO(archive.extractfile(member).read()))
            blue = np.asarray(raw.resize((1024,1024)))[:,:,2]
        dapi=np.clip(blue/max(np.percentile(blue,99.8),1),0,1)**.74
        return accession,fov,dapi,cells,high,near,far


    txt(.050,.957,'NeuroMet | Spatial glial RNA in mouse amyloidopathy',14.3,fontweight='bold')
    txt(.050,.920,'Age-associated lipid-related expression and local amyloid-β (Aβ) proximity',8.4,color=SLATE)
    rule(.897)
    head('a','Tissue and local Aβ exposure',.050,.871)
    head('b','Study design',.553,.871)

    acc,fov,dapi,cells,high,near,far=example_field()
    xy=cells[['CenterX_local_px','CenterY_local_px']].to_numpy()*510/4256
    for x,label in [(.050,'Nuclear image and Aβ-high cells'),(.290,'Near and far cells in the same field')]:
        txt(x,.845,label,6.8,color=SLATE)
    left = fig.add_axes([.050,.582,.210,.252])
    left.imshow(dapi,extent=(0,510,0,510),cmap='gray',vmin=0,vmax=1,origin='upper')
    left.scatter(xy[high,0],xy[high,1],s=6,facecolors='none',edgecolors='#ffc068',linewidths=.53)
    right = fig.add_axes([.290,.582,.210,.252],facecolor='#f5f7f9')
    right.scatter(*xy.T,s=2.5,color='#c2ccd3',linewidths=0)
    right.scatter(*xy[far].T,s=3.5,color=FAR,linewidths=0,alpha=.85)
    right.scatter(*xy[near].T,s=4.0,color=NEAR,linewidths=0,alpha=.96)
    right.scatter(*xy[high].T,s=6.7,facecolors='none',edgecolors=SEED,linewidths=.48)
    for ax,col in [(left,'white'),(right,INK)]:
        ax.set(xlim=(0,510),ylim=(0,510),aspect='equal',xticks=[],yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.plot([20,120],[23,23],solid_capstyle='butt',lw=1.15,color=col)
        ax.text(70,34,'100 µm',color=col,ha='center',va='bottom',fontsize=6.0)

    txt(.050,.565,f'{acc}, FOV {fov}  ·  18 months',6.3,color=SLATE)
    for x,label,color,marker in [(.288,'Aβ-high',SEED,'o'),(.363,'Near',NEAR,'o'),(.433,'Far',FAR,'o')]:
        fig.add_artist(Line2D([x],[.565],transform=fig.transFigure,marker=marker,markersize=3.6,
                              color=color,markerfacecolor='none' if label=='Aβ-high' else color,
                              linestyle='none', markeredgewidth=.7))
        txt(x+.009,.565,label,6.3,color=SLATE)

    card(.553,.794,.400,.045)
    txt(.564,.817,'Discovery panel',7.3,fontweight='bold')
    txt(.942,.817,'GSE152506',7.2,color=SLATE,ha='right')
    arrow((.752,.793),(.752,.769))
    fig.add_artist(Line2D([.648,.855],[.765,.765],transform=fig.transFigure,lw=.6,color='#7a8b98'))
    for x in (.648,.855):
        arrow((x,.765),(x,.744))

    for x,title,code,detail,n in [
        (.553,'Early posterior cortex','GSE318590','3–4 and 6–8 months','16 mice · 4 per group'),
        (.760,'Late Aβ neighborhoods','GSE263791','18 months · AppNL-G-F','4 mice · within-field pairs'),
    ]:
        card(x,.601,.193,.142,face='white')
        txt(x+.010,.721,title,7.1,fontweight='bold')
        txt(x+.010,.691,code,7.15,color=TEAL,fontweight='bold')
        txt(x+.010,.661,detail,6.65,color=SLATE)
        txt(x+.010,.627,n,6.30,color=INK)

    txt(.553,.565,'Cross-sectional sampling and mouse-level summaries',6.4,color=SLATE)
    rule(.540)
    head('c','Early microglial RNA',.050,.513)
    head('d','Within-field near–far contrast',.553,.513)
    early=pd.read_csv(results/'gse318590-author-annotated-mouse-scores.csv')
    early=early[early['Cell type'].eq('Microglia')]
    assert early['Mouse'].nunique()==16
    for p,(x,endpoint) in enumerate([(.104,'Glial lipid state'),(.327,'Hexb')]):
        ax=axes([x,.283,.174,.171])
        for age_i,age in enumerate(['3-4','6-8']):
            for genotype,offset,color in [('WT',-.18,TEAL),('App',.18,AMBER)]:
                points=early[(early['Age']==age)&(early.Genotype==genotype)].sort_values('Mouse')
                assert len(points)==4
                center=age_i+offset
                ax.scatter(center+np.linspace(-.080,.08,4),points[endpoint],color=color,
                           s=14,linewidth=.40,edgecolors='white',zorder=3)
                ax.hlines(points[endpoint].mean(),center-.115,center+.115,color=color,lw=1.0,zorder=2)
        ax.set_xlim(-.48,1.48)
        ax.set_xticks([0,1],['3–4','6–8'])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',color=GRID,linewidth=.45)
        ax.set_title('Lipid-state score' if p==0 else 'Hexb RNA',loc='left',fontsize=7.25,pad=4)
        if p==0:
            ax.set_ylabel('log₂(CPM + 1)',labelpad=2)
        ax.set_xlabel('Age (months)',labelpad=3)
    for x,label,color in [(.124,'WT',TEAL),(.188,'AppNL-G-F',AMBER)]:
        fig.add_artist(Line2D([x],[.221],transform=fig.transFigure, marker='o', markersize=3.7,
                              markeredgewidth=0,color=color,linestyle='none'))
        txt(x+.011,.221,label,6.6)
    txt(.285,.221,'Author cell labels · n = 4 per group',6.25,color=SLATE)
    txt(.050,.191,'Genotype and assay run were confounded.',6.45,color=SLATE)

    late=pd.read_csv(results/'gse263791-pilot-mouse-contrasts.csv')
    mice=sorted(late.Mouse.unique())
    endpoints=['Glial lipid state','Hexb','Negative probes']
    for i,(x,cell_type) in enumerate([(.651,'Microglia'),(.818,'Astrocytes')]):
        ax=axes([x,.286,.136,.168])
        subset=late[late['Cell type']==cell_type].set_index('Mouse')
        for j,mouse in enumerate(mice):
            if mouse in subset.index:
                shift=(j-1.5)*.13
                ax.scatter(subset.loc[mouse,endpoints].astype(float),np.array([2,1,0])+shift,
                           c=MICE[j],s=13,edgecolor='white',linewidth=.43,zorder=3,
                           marker='D' if j%2 else 'o')
        ax.axvline(0,lw=.65,color='#728493')
        ax.axhline(.5,lw=.45,color=GRID)
        ax.axhline(1.5,lw=.45,color=GRID)
        ax.set(ylim=(-.47,2.49),xlim=(-.57,.67))
        ax.set_xticks([-.5,0,.5],['−0.5','0','0.5'])
        ax.set_yticks([2,1,0],['Lipid state','Hexb','Negative probes'] if i==0 else ['', '', ''])
        ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(f'{cell_type}  ·  {len(subset)} mice',loc='left',fontsize=7.25,pad=4)

    txt(.802,.238,'Near / far, log₂ rate ratio',6.9,ha='center')
    for j,label in enumerate(['M1','M2','M3','M4']):
        x=.687+j*.056
        fig.add_artist(Line2D([x],[.211],transform=fig.transFigure,marker='D' if j%2 else 'o',
                              markersize=3.5,color=MICE[j],linestyle='none',markeredgewidth=0))
        txt(x+.010,.211,label,6.25,color=SLATE)
    txt(.553,.185,'Aβ distance is a staining proxy. Negative probes also shifted.',6.45,color=SLATE)
    rule(.166)
    head('e','Planned benchmark against measured lipids',.050,.141)
    for x,title,detail in [
        (.050,'Spatial RNA and context','Age, anatomy and cell class'),
        (.368,'GPR-informed predictor','Anatomy, Ridge and GPR-only baselines'),
        (.686,'Spatial mass spectrometry','Paired RNA and MSI in held-out animals'),
    ]:
        card(x,.034,.267,.075)
        txt(x+.011,.084,title,7.25,fontweight='bold')
        txt(x+.011,.056,detail,6.05,color=SLATE)
    for x in (.317,.635):
        arrow((x+.007,.071),(x+.042,.071))

    fig.savefig(output/'NeuroMet-Figure1.pdf',dpi=420,
                metadata={'Title':'NeuroMet Figure 1 | Spatial glial RNA in mouse amyloidopathy',
                          'Subject':'Public CosMx evidence and planned held-out chemical benchmark'})
    fig.savefig(output/'NeuroMet-Figure1.png',dpi=350)
    plt.close(fig)
    print(f'Figure 1 example field {acc} FOV {fov}; {len(cells)} measured centroids.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with GSE263791 GEO files")
    parser.add_argument("--results", type=Path, required=True, help="Directory with pilot result tables")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the PDF and PNG")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render_figure(args.data, args.results, args.output)


if __name__ == "__main__":
    main()
