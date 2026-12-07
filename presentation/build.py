"""Draw talk figures and mux slide frames with the locally rendered narration."""
import json
from pathlib import Path
import subprocess
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"presentation"
TMP = ROOT/".cache/video"
TMP.mkdir(parents=True, exist_ok=True)
SCENES = json.loads((OUT/"narration.json").read_text())
INK, MUTED, GREEN, AMBER, PAPER = "#172d37", "#50676c", "#006f70", "#a64a26", "#fbfaf5"


def label(fig, x, y, s, size, color=INK, weight="normal"):
    fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, va="top", linespacing=1.25)


def slide(i):
    fig = plt.figure(figsize=(16,9),facecolor=PAPER)
    label(fig,.065,.936,"SI 671   /   MOVIELENS 32M",16,GREEN,"bold")
    label(fig,.065,.858,SCENES[i]["title"],36,weight="bold")
    label(fig,.065,.067,"Shawn Ruan    •    Popularity bias in movie recommendations",14,MUTED)
    label(fig,.90,.067,f"{i+1} / 7",14,MUTED)
    return fig


def columns(fig, rows):
    for j,(heading,body) in enumerate(rows):
        x = .065+.31*j
        label(fig,x,.65,heading,30,GREEN,"bold")
        label(fig,x,.54,body,22)


def build_frames():
    with PdfPages(OUT/"slides.pdf") as pdf:
        for i in range(len(SCENES)):
            f=slide(i)
            if i==0:
                label(f,.065,.65,"649   →   1,041",76,GREEN,"bold")
                label(f,.068,.45,"distinct movies recommended by item neighbors",28)
                label(f,.068,.29,"2,788 returning users   ·   10 recommendations each",21,MUTED)
            elif i==1:
                columns(f,[("2019–2021","Fit all three models\n20,000 sampled users\n55,997 known movies"),
                           ("2022","Select penalties\n3,861 users with\nreachable positives"),
                           ("2023","Evaluate through Oct 12\n2,788 users with\nreachable positives")])
                label(f,.065,.265,"22.5% of positive test ratings fell outside the frozen catalog.",24,AMBER)
            elif i==2:
                label(f,.065,.665,"Relevance score  −  penalty × movie popularity",33,GREEN,"bold")
                label(f,.065,.53,"Uniform",24,weight="bold")
                label(f,.29,.53,"Everyone receives the same penalty.",23)
                label(f,.065,.43,"Taste-scaled",24,weight="bold")
                label(f,.29,.43,"Less mainstream training histories receive larger penalties.",23)
                label(f,.065,.265,"Validation floor: retain 95% of each model’s original NDCG@10.",23,AMBER)
            elif i==3:
                ax=f.add_axes([.19,.27,.53,.39],facecolor=PAPER)
                vals=[649,937,1041]
                ax.barh(range(3),vals,color=[MUTED,AMBER,GREEN],height=.52)
                ax.set(yticks=range(3),yticklabels=["Baseline","Uniform","Taste-scaled"],xlim=(0,1240),ylim=(2.5,-.5))
                ax.tick_params(axis="both",labelsize=17,length=0)
                ax.spines[["top","right","left"]].set_visible(False)
                for j,n in enumerate(vals):
                    ax.text(n+15,j,f"{n:,}",va="center",size=18)
                label(f,.19,.20,"Distinct movies across all test lists",18,MUTED)
                label(f,.735,.63,"98.7%",44,GREEN,"bold")
                label(f,.735,.51,"of baseline\nNDCG retained",22)
                label(f,.735,.32,"2.03% tail slots",19,AMBER)
            elif i==4:
                cols=["Training taste","Test users","Δ popularity","Δ NDCG@10"]
                rows=[["Lower","1,735","−0.0322","−0.00211"],["Middle","800","−0.0020","+0.00058"],["Upper","253","−0.0002","−0.00036"]]
                for x,h in zip([.07,.32,.52,.75],cols):
                    label(f,x,.64,h,20,MUTED,"bold")
                for n,row in enumerate(rows):
                    for x,s in zip([.07,.32,.52,.75],row):
                        label(f,x,.54-n*.10,s,25,GREEN if n==0 else INK)
                label(f,.07,.205,"Taste-scaled item neighbors compared with the unpenalized model.",19,MUTED)
            elif i==5:
                columns(f,[("2nd → 1st","Seven\n(1995)"),("8th → 6th","There Will Be Blood\n(2007)"),("7th → 8th","Forrest Gump\n(1994) • held-out hit")])
                label(f,.065,.29,"All ten films stayed on this user’s list. Two matched later positive ratings.",21,MUTED)
            else:
                label(f,.065,.665,"Who gets the penalty matters for exposure",34,GREEN,"bold")
                label(f,.065,.53,"32 shuffled assignments produced similar aggregate NDCG and popularity.",23)
                label(f,.065,.395,"Next study",21,AMBER,"bold")
                label(f,.065,.32,"Collect judgments on newly surfaced films and repeat across time windows.",22)
                label(f,.065,.18,"Source: GroupLens MovieLens 32M     •     Synthetic narration: Microsoft Zira",16,MUTED)
            pdf.savefig(f,facecolor=PAPER)
            f.savefig(TMP/f"scene-{i}.png",dpi=100,facecolor=PAPER)
            plt.close(f)


def mux():
    clips=[]
    for i in range(len(SCENES)):
        with wave.open(str(TMP/f"voice-{i}.wav")) as w:
            params=w.getparams()
            assert (params.nchannels,params.sampwidth)==(1,2)
            clips.append(w.readframes(w.getnframes()))
    rate=params.framerate
    spare=300*rate-sum(len(c)//2 for c in clips)
    if spare < 0:
        raise ValueError("Narration exceeds five minutes")
    padding,extra=divmod(spare,len(clips))
    manifest=[]
    boundary=0
    with wave.open(str(TMP/"talk.wav"),"wb") as w:
        w.setparams(params)
        for i,c in enumerate(clips):
            n=padding+int(i<extra)
            w.writeframes(c+bytes(n*2))
            boundary+=(len(c)//2+n)/rate
            manifest.extend([f"file 'scene-{i}.png'",f"duration {(len(c)//2+n)/rate:.8f}"])
    manifest.append(f"file 'scene-{len(clips)-1}.png'")
    (TMP/"frames.txt").write_text("\n".join(manifest)+"\n")
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","concat","-safe","0",
        "-i",str(TMP/"frames.txt"),"-i",str(TMP/"talk.wav"),"-vf","fps=12","-c:v","libx264",
        "-tune","stillimage","-crf","22","-pix_fmt","yuv420p","-c:a","aac","-b:a","96k",
        "-t","300","-movflags","+faststart",str(OUT/"project-video.mp4")],check=True)


if __name__=="__main__":
    build_frames()
    mux()
