"""Training controls for the reproducible v8 architecture and optimizer search."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import math
import time

import numpy as np
import torch


def internal_donor_mask(donors, outer):
    return np.array([hashlib.sha256(f"v8-hpo-inner-v1/{d}".encode()).digest()[0]<51 for d in donors]) & ~outer


@dataclass(frozen=True)
class TrainingOptions:
    accumulation: int = 1
    weight_decay: float = .02
    lora_lr: float | None = None
    warmup_ratio: float | None = None
    scheduler: str = "cosine"
    gradient_clip: float = 2.
    jepa_weight: float = .35
    rank_weight: float = .15
    rank_min_observations: int = 8
    weighting: str = "fixed"
    task_weights: dict = field(default_factory=dict)
    sampling: str = "task-balanced"
    panel_weights: dict = field(default_factory=dict)
    target_weights: dict = field(default_factory=dict)
    teacher_strategy: str = "frozen"
    ema_decay: float = .99
    timing_updates: int = 0
    task_checkpoints: bool = False
    donor_balanced: bool = False
    observed_targets_only: bool = False
    joint_donor_teacher: bool = False
    balanced_loss: bool = False

    def __post_init__(self):
        positive=[self.accumulation,self.gradient_clip,*self.task_weights.values(),
                  *self.panel_weights.values(),*self.target_weights.values()]
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Invalid positive training option")
        if self.lora_lr is not None and not (math.isfinite(self.lora_lr) and self.lora_lr>0):
            raise ValueError("Invalid LoRA learning rate")
        if self.warmup_ratio is not None and not 0<=self.warmup_ratio<1:
            raise ValueError("Invalid warmup ratio")
        if (self.scheduler not in {"cosine","linear","constant"}
                or self.weighting not in {"fixed","gradnorm","uncertainty"}
                or self.sampling not in {"natural","task-balanced","dataset-balanced","task-assay-balanced"}
                or self.teacher_strategy not in {"frozen","online-ema"}
                or not 0<self.ema_decay<1 or self.jepa_weight<0 or self.weight_decay<0
                or not math.isfinite(self.rank_weight) or self.rank_weight<0
                or not isinstance(self.rank_min_observations,int) or self.rank_min_observations<2):
            raise ValueError("Unknown or out-of-range training option")

    def lr_factor(self,step,total):
        warmup=min(160,total//10) if self.warmup_ratio is None else int(total*self.warmup_ratio)
        if step<warmup:
            return (step+1)/warmup
        if self.warmup_ratio is None:
            fraction=min(1.,step/total)
        else:
            fraction=min(1.,(step-warmup)/max(1,total-warmup))
        if self.scheduler=="constant":
            return 1.
        decay=1-fraction if self.scheduler=="linear" else (1+math.cos(math.pi*fraction))/2
        return .25+.75*decay


class BatchTiming:
    def __init__(self, device):
        self.device=device
        self.enabled=False
        self.seconds={}
        self.updates=0

    @contextmanager
    def phase(self, name):
        if not self.enabled:
            yield
            return
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        start=time.monotonic()
        yield
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        self.seconds[name]=self.seconds.get(name,0.)+time.monotonic()-start


def sample_batch(study,tasks,queues,rng,options,sample_index,batch):
    """Draw a deterministic matrix row batch while keeping each assay label space intact."""
    if options.sampling=="task-balanced" and not options.panel_weights and not options.donor_balanced:
        task=tuple(tasks)[sample_index%len(tasks)]
        if not queues.get(task):
            schedule=[]
            for panel in tasks[task]:
                rows=rng.permutation(panel.train)
                schedule.extend((panel,rows[i:i+batch]) for i in range(0,len(rows),batch))
            queues[task]=[schedule[j] for j in rng.permutation(len(schedule))]
        return queues[task].pop()
    available=study.slices
    if options.sampling in {"task-balanced","task-assay-balanced"}:
        available=tasks[tuple(tasks)[sample_index%len(tasks)]]
    weights=np.array([options.panel_weights.get(panel.label,1.)*
                      (1 if options.sampling in {"dataset-balanced","task-assay-balanced"} else len(panel.train)) for panel in available],float)
    panel=available[rng.choice(len(available),p=weights/weights.sum())]
    key=panel.label
    if not queues.get(key):
        rows=(sample_donor_rows(study.prepared.donors[panel.global_rows],panel.train,rng)
              if options.donor_balanced else rng.permutation(panel.train))
        queues[key]=list(reversed([(panel,rows[i:i+batch]) for i in range(0,len(rows),batch)]))
    return queues[key].pop()



def sample_donor_rows(donors, fitting, rng):
    grouped = {}
    for row in fitting:
        grouped.setdefault(donors[row], []).append(row)
    return rng.permutation([candidates[rng.integers(len(candidates))] for candidates in grouped.values()])


def sample_targets(eligible, values, rows, size, rng, observed_only):
    if observed_only:
        present = np.isfinite(values[np.ix_(rows, eligible)]).any(axis=0)
        eligible = eligible[present]
    return rng.choice(eligible, min(size, len(eligible)), replace=False)

def gradient_balance(task,loss_value,gradient_norm,statistics):
    first,average,norm=statistics.get(task,(loss_value,loss_value,gradient_norm))
    statistics[task]=(first,.95*average+.05*loss_value,.95*norm+.05*gradient_norm)
    ratios=np.array([max(avg,1e-6)/max(initial,1e-6) for initial,avg,_ in statistics.values()])
    _,average,norm=statistics[task]
    scale=(max(average,1e-6)/max(first,1e-6)/ratios.mean())**.5
    return float(np.clip(scale*np.mean([v[2] for v in statistics.values()])/max(norm,1e-8),.2,5.))
