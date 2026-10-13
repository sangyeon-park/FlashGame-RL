"""Protected, fresh-only PQN replication using the existing trainer."""
import gc
import os
import time
from pathlib import Path
import torch
from .config import PQNConfig,EnvConfig
from .qwop_ablation import MemoryGate,write
from .train_pqn import train,set_seed


def pipeline(manifest):
    if any(k in manifest for k in ('resume','source_best','model_initialization')):
        raise ValueError('From scratch only')
    c=PQNConfig(**manifest['pqn_config']);c.validate()
    e=EnvConfig(**manifest['jobs'][0]['env_config']);e.validate()
    e.validate_training_objective(c)
    group=Path(manifest['group']);out=Path(manifest['jobs'][0]['output'])
    torch.set_num_threads(1)
    from .agent import PQNAgent
    from .training_summary import model_diagram
    with torch.random.fork_rng():
        set_seed(c.seed)
        preview_agent=PQNAgent(c,'cpu')
        diagram=model_diagram(preview_agent.model,e)
        resolved=dict(config=c.to_dict(),env_config=e.to_dict(),diagram=diagram,
            parameter_count=sum(p.numel() for p in preview_agent.model.parameters()),
            initialization='fresh model/optimizer; no checkpoint input',device='cpu',torch_threads=1)
        write(out/'run_support/resolved_config.json',resolved)
        print(diagram,flush=True)
        del preview_agent
    from .qwop_chrome_runtime import ChromeRuntime
    from .qwop_multiprocess import VectorProcessQWOPEnv
    original=ChromeRuntime.eval
    original_dispatch=VectorProcessQWOPEnv._dispatch
    gate=MemoryGate(out/'run_support/memory_gate.json')
    def guarded(runtime,code):gate.wait();return original(runtime,code)
    def guarded_dispatch(runtime,command):gate.wait();return original_dispatch(runtime,command)
    ChromeRuntime.eval=guarded
    VectorProcessQWOPEnv._dispatch=guarded_dispatch
    started=time.perf_counter()
    try:
        write(group/'study_status.json',dict(state='preflight',worker_pid=os.getpid()))
        probe=train(c,e,16384,group/'preflight_output','training','cpu',baseline_episodes=1)
        if probe['state']!='completed':raise RuntimeError('PQN preflight failed')
        from .qwop_ablation import read
        initial_hash=read(group/'preflight_output/config.json')['initial_model_sha256']
        write(group/'preflight.json',dict(state='passed',global_step=probe['global_step'],
            initial_model_sha256=initial_hash,discarded_model_and_optimizer=True))
        del probe;gc.collect()
        write(group/'study_status.json',dict(state='training',worker_pid=os.getpid()))
        result=train(c,e,manifest.get('requested_frames',30000000),out,'training','cpu',
                     baseline_episodes=manifest.get('baseline_episodes',100),prepared_output=True)
        if read(out/'config.json')['initial_model_sha256']!=initial_hash:
            raise RuntimeError('PQN main initial model differs from fresh seed-matched preflight')
        write(group/'study_status.json',dict(state=result['state'],worker_pid=os.getpid(),worker_exit_code=0,
            global_step=result['global_step'],pipeline_elapsed_seconds=time.perf_counter()-started))
        return 0
    except BaseException as error:
        write(group/'study_status.json',dict(state='failed',worker_pid=os.getpid(),error=repr(error)))
        raise
    finally:
        ChromeRuntime.eval=original
        VectorProcessQWOPEnv._dispatch=original_dispatch
