"""Score-only CoinItem/ItemData tracking; does not alter observations or rewards."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
from pathlib import Path

import numpy as np

DATA = json.loads(resource_path("RL/assets/struggling_score.json").read_text(encoding="utf-8"))
TEMPLATES = {}
for template in DATA["templates"]:
    TEMPLATES.setdefault(tuple(template[0]),[]).append(template[1:])
MAX_ITEMS = max(len(column) for template in DATA["templates"] for column in template[1:])
MARKER_RECTS = np.array([p["rect"] for p in DATA["pose_markers"]])
MARKER_TRANSLATIONS = np.array([p["translation"] for p in DATA["pose_markers"]])
MARKER_SCALES = np.array([p["scale"] for p in DATA["pose_markers"]])
COIN_BOUNDS = np.array(DATA["coin_bounds"])


class CoinScore:
    def __init__(self, num_envs, seed):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed,0x434F494E]))
        self.scores = np.zeros(num_envs,dtype=np.int64)
        self.pending = [[] for _ in range(num_envs)]
        self.group = np.zeros(num_envs,dtype=np.int64)
        self.remaining = np.full((num_envs,9),-1,dtype=np.int64)
        # At most seven columns survive from x≈750 down to x=-150.
        self.column_x = np.full((num_envs,8),-np.inf)
        self.items = np.full((num_envs,8,MAX_ITEMS),-1,dtype=np.int64)
        self.item_group = np.zeros((num_envs,8),dtype=np.int64)

    def reset(self, mask):
        self.scores[mask]=0
        self.group[mask]=0
        self.remaining[mask]=-1
        self.column_x[mask]=-np.inf
        self.items[mask]=-1
        for idx in np.flatnonzero(mask):
            self.pending[idx]=[]

    def draw_columns(self, choices):
        return choices[self.rng.integers(len(choices))] if choices else []

    def queue_pattern(self, idx, pattern):
        if self.pending[idx]:
            return
        choices=TEMPLATES.get(tuple(pattern),[])
        columns=self.draw_columns(choices)
        self.pending[idx]=list(columns)
        self.group[idx]=(self.group[idx]+1)%9
        gold=sum(v<100 for column in columns for v in column)
        self.remaining[idx,self.group[idx]]=gold if gold else -1

    def scroll(self, speed):
        self.column_x-=speed[:,None]

    def spawn(self, ids, positions):
        for idx,x in zip(ids,positions):
            values=self.pending[idx].pop(0) if self.pending[idx] else []
            if not values:
                continue
            slots=np.flatnonzero(~np.isfinite(self.column_x[idx]))
            if not len(slots):
                raise RuntimeError("Coin column capacity exceeded")
            slot=slots[0]
            self.column_x[idx,slot]=x
            self.items[idx,slot,:len(values)]=values
            self.item_group[idx,slot]=self.group[idx]
        # CoinItem.deleteItem is called only on block-spawn frames.
        stale=self.column_x[ids]<-150
        for idx,mask in zip(ids,stale):
            self.column_x[idx,mask]=-np.inf
            self.items[idx,mask]=-1

    @staticmethod
    def collector_bounds(y, pose, rotation):
        rect=MARKER_RECTS[pose]
        xs=np.stack((rect[:,0],rect[:,2],rect[:,2],rect[:,0]),axis=1)
        ys=np.stack((rect[:,1],rect[:,1],rect[:,3],rect[:,3]),axis=1)
        # Only attached-rope body rotates. Other poses replace it with a fresh
        # timeline instance whose item marker is constant throughout animation.
        angle=np.radians(np.where(pose==3,rotation,0.))
        cosine=np.cos(angle)[:,None]*MARKER_SCALES[pose,None]
        sine=np.sin(angle)[:,None]*MARKER_SCALES[pose,None]
        x=xs*cosine-ys*sine+200+MARKER_TRANSLATIONS[pose,0,None]
        yy=xs*sine+ys*cosine+y[:,None]+MARKER_TRANSLATIONS[pose,1,None]
        return np.stack((x.min(1),yy.min(1),x.max(1),yy.max(1)),axis=1)

    def collect(self, y, pose, rotation, level):
        live=self.items>=0
        if not live.any():
            return
        code=self.items%100
        bounds=COIN_BOUNDS[(self.items>=100).astype(int)]
        x=self.column_x[:,:,None]-58.5+(code%4)*37.5
        yy=40+(code//4)*37
        cat=self.collector_bounds(y,pose,rotation)
        hit=live & (x+bounds[...,2]>=cat[:,None,None,0]) & (x+bounds[...,0]<=cat[:,None,None,2]) \
            & (yy+bounds[...,3]>=cat[:,None,None,1]) & (yy+bounds[...,1]<=cat[:,None,None,3])
        # Iteration follows native column/coin order, including the nine-slot
        # bonus counter reuse behavior. Bounds describe MovieClip.hitTest boxes.
        for idx in np.flatnonzero(hit.any(axis=(1,2))):
            for column,item in zip(*np.where(hit[idx])):
                gold=self.items[idx,column,item]<100
                self.scores[idx]+=50-level[idx]*5 if gold else 5
                if gold:
                    self.remaining[idx,self.item_group[idx,column]]-=1
                for group in np.flatnonzero(self.remaining[idx]==0):
                    bonus=100+level[idx]*20
                    # AddNum.Add truncates .1; SecurityNumber permits increments
                    # up to 200 (setRangeMAX), rejecting the level-6 bonus of 220.
                    if bonus<=200:
                        self.scores[idx]+=bonus
                    self.remaining[idx,group]=-1
                self.items[idx,column,item]=-1
