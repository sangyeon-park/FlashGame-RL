"""EDIT HERE: all QWOP Python task reward formulas, grouped by task name.

Wrappers only manage episode state/reset. Changing a formula here changes
training AND evaluation. Native progress/completion_time formulas are in
reward.js in this same directory, because those run in the JS engine.
"""
import torch

# === completion_distance (DEFAULT): terminal target and frame settlement ===
COMPLETION_DISTANCE_HORIZON = 7500
COMPLETION_DISTANCE_FAST_FINISH = 1500
def completion_distance_episode_target(frame, final_phi, clean):
    """50s clean=1, 250s clean=0; failure=-1+clipped torso distance/100."""
    return torch.where(clean, ((COMPLETION_DISTANCE_HORIZON-frame)/(COMPLETION_DISTANCE_HORIZON-COMPLETION_DISTANCE_FAST_FINISH)).clamp(0,1), -1+final_phi.clamp(0,1))


def completion_distance_frame_reward(previous_phi, next_phi, initial_phi, frame, done, clean):
    # Signed progress is paid on every frame, including terminal frames. Only
    # the outcome correction remains at termination; there is no time-cost
    # refund. Telescoping gives exactly completion_distance_episode_target, even when initial Phi
    # is nonzero. Speed enters the clean outcome target only.
    running=next_phi-previous_phi
    settlement=completion_distance_episode_target(frame,next_phi,clean)+initial_phi-previous_phi
    return torch.where(done,settlement,running)



# === bounded_progress: constants, frame reward, report units ===
BOUNDED_DISTANCE_LIMIT_M = 150.
BOUNDED_TIME_COST = .01
BOUNDED_CLEAN_BONUS = 20.
BOUNDED_FAILURE_COST = 5.
BOUNDED_NORMALIZER = 170.
BOUNDED_HORIZON = 7500


def bounded_distance(distance, initial_distance):
    return (distance-initial_distance).clamp(0., BOUNDED_DISTANCE_LIMIT_M)


def bounded_frame_reward(previous, current, done, clean):
    bonus = torch.where(clean, BOUNDED_CLEAN_BONUS, -BOUNDED_FAILURE_COST)
    return (current-previous-BOUNDED_TIME_COST+torch.where(done, bonus, 0.))/BOUNDED_NORMALIZER


def bounded_episode_return(progress, frames, clean):
    frames = frames.to(dtype=progress.dtype)
    bonus = torch.where(clean, BOUNDED_CLEAN_BONUS, -BOUNDED_FAILURE_COST)
    return (progress-BOUNDED_TIME_COST*frames+bonus)/BOUNDED_NORMALIZER



# === landing_dense: constants, frame reward, report units ===
LANDING_DISTANCE_LIMIT_M=150.
LANDING_TIME_COST=.01
LANDING_CLEAN_BONUS=20.
LANDING_FAILURE_COST=5.
LANDING_NORMALIZER=190.
LANDING_HORIZON=7500
LANDING_FINISH_ZONE_START=80.
LANDING_FINISH_ZONE_WIDTH=30.
LANDING_FINISH_ZONE_CREDIT=20.

def landing_distance(distance,initial_distance):
    return (distance-initial_distance).clamp(0.,LANDING_DISTANCE_LIMIT_M)

def landing_finish_potential(progress):
    return progress+LANDING_FINISH_ZONE_CREDIT*((progress-LANDING_FINISH_ZONE_START)/LANDING_FINISH_ZONE_WIDTH).clamp(0.,1.)

def landing_frame_reward(previous,current,done,clean):
    bonus=torch.where(clean,LANDING_CLEAN_BONUS,-LANDING_FAILURE_COST)
    return landing_finish_potential(current)-landing_finish_potential(previous)-LANDING_TIME_COST+torch.where(done,bonus,0.)

def landing_episode_return(progress,frames,clean):
    bonus=torch.where(clean,LANDING_CLEAN_BONUS,-LANDING_FAILURE_COST)
    return (landing_finish_potential(progress)-LANDING_TIME_COST*frames.to(progress.dtype)+bonus)/LANDING_NORMALIZER


# === completion_priority: constants, frame reward, report units ===
PRIORITY_DISTANCE_LIMIT_M=100.
PRIORITY_TIME_COST=.02
PRIORITY_CLEAN_BONUS=100.
PRIORITY_FAILURE_COST=50.
PRIORITY_NORMALIZER=200.
PRIORITY_HORIZON=7500

def priority_distance(distance,initial_distance):
    return (distance-initial_distance).clamp(0.,PRIORITY_DISTANCE_LIMIT_M)

def priority_frame_reward(previous,current,done,clean):
    # A native clean landing certifies track completion even if torso position
    # differs slightly from the native landing-contact score. No time refund.
    achieved=torch.where(done & clean,torch.full_like(current,PRIORITY_DISTANCE_LIMIT_M),current)
    bonus=torch.where(clean,PRIORITY_CLEAN_BONUS,-PRIORITY_FAILURE_COST)
    return achieved-previous-PRIORITY_TIME_COST+torch.where(done,bonus,0.)

def priority_episode_return(progress,frames,clean):
    achieved=torch.where(clean,torch.full_like(progress,PRIORITY_DISTANCE_LIMIT_M),progress)
    bonus=torch.where(clean,PRIORITY_CLEAN_BONUS,-PRIORITY_FAILURE_COST)
    return (achieved-PRIORITY_TIME_COST*frames.to(progress.dtype)+bonus)/PRIORITY_NORMALIZER


# === curriculum: episode-fixed mix of dense and finite rewards ===
CURRICULUM_HORIZON=7500
CURRICULUM_PROGRESS_SCALE=100
CURRICULUM_FINITE_SCALE=100
CURRICULUM_TIME_COST=.01
CURRICULUM_CLEAN_BONUS=20.
CURRICULUM_FAILURE_COST=5.
def curriculum_frame_reward(previous_phi,next_phi,frame,done,clean,mix):
    dense=CURRICULUM_PROGRESS_SCALE*(next_phi-previous_phi)-CURRICULUM_TIME_COST+torch.where(done,
        torch.where(clean,CURRICULUM_CLEAN_BONUS,-CURRICULUM_FAILURE_COST),0.)
    finite=-1/CURRICULUM_HORIZON+torch.where(done,torch.where(clean,1.,-(CURRICULUM_HORIZON-frame)/CURRICULUM_HORIZON),0.)
    finite+=torch.where(done,0.,next_phi)-previous_phi
    return (1-mix)*dense+mix*CURRICULUM_FINITE_SCALE*finite




# === Legacy checkpoint value bounds ===
from dataclasses import dataclass
from torch import nn
"""Optional QWOP task return bounds, supplied to a generic model as a callable."""


@dataclass(frozen=True)
class CompletionValueBounds:
    curriculum: bool=False

    def initialize(self,head):
        if self.curriculum:
            nn.init.constant_(head.bias,-.4054651081)
            with torch.no_grad():head.weight.mul_(.01)
        else:nn.init.constant_(head.bias,-4.)

    def __call__(self,observations,raw):
        phi=observations[:,0:1].clamp(0.,1.)
        remaining=1.-observations[:,287:288].clamp(0.,1.)
        lower=-remaining-phi;upper=1.-phi
        if self.curriculum:
            mix=observations[:,288:289].clamp(0.,1.)
            lower=(1-mix)*(-100*phi-75*remaining-5)+mix*100*lower
            upper=(1-mix)*(100*(1-phi)+20)+mix*100*upper
        value=lower+(upper-lower)*raw.sigmoid()
        return torch.minimum(upper,torch.maximum(lower,value))
