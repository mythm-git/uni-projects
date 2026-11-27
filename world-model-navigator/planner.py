"""Random-shooting MPC: all future states come from the learned network."""
import heapq
import math
import time
import numpy as np
import torch
from world_model import features

def waypoint(state, spacing=.3):
    # Programmed geometry guidance only; it never predicts dynamics.
    nx, ny = 34, 21
    obstacles=state["obstacles"]
    def clear(i,j):
        x,y=i*spacing,j*spacing
        if x<.22 or x>9.78 or y<.22 or y>5.78: return False
        return not any(r["x"]-.3<x<r["x"]+r["w"]+.3 and
                       r["y"]-.3<y<r["y"]+r["h"]+.3 for r in obstacles)
    def nearest(p):
        candidates=((i,j) for i in range(1,nx) for j in range(1,ny) if clear(i,j))
        return min(candidates,key=lambda q:(q[0]*spacing-p[0])**2+(q[1]*spacing-p[1])**2,default=None)
    start, goal = nearest(state["position"]), nearest(state["goal"])
    if start is None or goal is None: return None
    queue=[(0,start)]; cost={start:0}; parent={}
    while queue:
        _,node=heapq.heappop(queue)
        if node==goal: break
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt=(node[0]+dx,node[1]+dy)
            if not (0<=nxt[0]<nx and 0<=nxt[1]<ny and clear(*nxt)): continue
            if dx and dy and (not clear(node[0]+dx,node[1]) or not clear(node[0],node[1]+dy)): continue
            new=cost[node]+math.hypot(dx,dy)
            if new<cost.get(nxt,float("inf")):
                cost[nxt]=new; parent[nxt]=node
                heapq.heappush(queue,(new+math.hypot(goal[0]-nxt[0],goal[1]-nxt[1]),nxt))
    if goal not in cost: return None
    route=[goal]
    while route[-1]!=start: route.append(parent[route[-1]])
    route.reverse()
    if len(route) <= 7:
        origin=np.asarray(state['position'],dtype=float); end=np.asarray(state['goal'],dtype=float)
        def clear_point(p):
            return (.22<=p[0]<=9.78 and .22<=p[1]<=5.78 and
                    not any(r['x']-.3<p[0]<r['x']+r['w']+.3 and
                            r['y']-.3<p[1]<r['y']+r['h']+.3 for r in obstacles))
        if not clear_point(end): return None
        if all(clear_point(origin+(end-origin)*t) for t in np.linspace(0,1,21)):
            return end.astype(np.float32)
    selected=route[min(6,len(route)-1)]
    return np.array(selected,dtype=np.float32)*spacing

class MPC:
    def __init__(self, model, seed=0, candidates=64, horizon=30, action_interval=5):
        self.model=model.eval(); self.rng=np.random.default_rng(seed)
        self.candidates=candidates; self.horizon=horizon; self.action_interval=action_interval

    def plan(self,state):
        started=time.perf_counter()
        target=waypoint(state)
        if target is None:
            return {"action":[0.,0.],"status":"unreachable","paths":[],"latency_ms":(time.perf_counter()-started)*1000}
        n=self.candidates
        pos=np.array(state["position"],dtype=np.float32)
        vel=np.array(state["velocity"],dtype=np.float32)
        direction=target-pos
        desired=direction/max(np.linalg.norm(direction),.001)*1.5
        guide=np.clip((desired-vel)*.75,-1,1)
        actions=self.rng.normal(guide,.65,(n,math.ceil(self.horizon/self.action_interval),2)).astype(np.float32)
        actions[0,:,:]=guide
        norm=np.maximum(1.,np.linalg.norm(actions,axis=2,keepdims=True))
        actions/=norm
        states=np.repeat(np.array([*pos,*vel],dtype=np.float32)[None,:],n,axis=0)
        trajectories=[states[:,:2].copy()]
        score=np.zeros(n)
        with torch.inference_mode():
            for t in range(self.horizon):
                act=actions[:,t//self.action_interval,:]
                batch=[]
                for i in range(n):
                    s={"position":states[i,:2],"velocity":states[i,2:],"obstacles":state["obstacles"]}
                    batch.append(features(s,act[i]))
                delta=self.model(torch.from_numpy(np.stack(batch))).numpy()
                states+=delta
                trajectories.append(states[:,:2].copy())
                # Soft penalty on imagined overlap, not a physical transition.
                for r in state["obstacles"]:
                    dx=np.maximum(np.maximum(r["x"]-states[:,0],0),states[:,0]-(r["x"]+r["w"]))
                    dy=np.maximum(np.maximum(r["y"]-states[:,1],0),states[:,1]-(r["y"]+r["h"]))
                    score+=np.maximum(.26-np.hypot(dx,dy),0)*.2
            score+=np.linalg.norm(states[:,:2]-target,axis=1)
            score+=.16*np.linalg.norm(states[:,2:],axis=1)
            score+=.01*(actions**2).sum(axis=(1,2))
        best=int(np.argmin(score))
        paths=np.stack(trajectories,axis=1)
        return {"action":actions[best,0].tolist(),"status":"planning","target":target.tolist(),
                "paths":paths.tolist(),"selected":best,"latency_ms":(time.perf_counter()-started)*1000}
