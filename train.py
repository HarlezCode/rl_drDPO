import torch
torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn as nn
import transformers
from utils import get_local_dir, get_local_run_dir, disable_dropout, init_distributed, get_open_port
import os
import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf, DictConfig
import trainers
import wandb
import json
import socket
from typing import Optional, Set, Tuple
import resource
import signal
import threading


OmegaConf.register_new_resolver("get_local_run_dir", lambda exp_name, local_dirs: get_local_run_dir(exp_name, local_dirs))


class TrainingInterrupted(Exception):
    """Raised when the process receives SIGTERM, e.g. when a session is stopped."""


def _raise_on_sigterm(signum, frame):
    raise TrainingInterrupted(f'received signal {signum}')


def worker_main(rank: int, world_size: int, config: DictConfig, policy: Optional[nn.Module] = None, reference_model: Optional[nn.Module] = None):
    """Main function for each worker process (may be only 1 for BasicTrainer/TensorParallelTrainer)."""
    if policy is None:
        policy, reference_model = build_models(config)

    if 'FSDP' in config.trainer:
        init_distributed(rank, world_size, port=config.fsdp_port)
    
    if config.debug:
        wandb.init = lambda *args, **kwargs: None
        wandb.log = lambda *args, **kwargs: None

    if rank == 0 and config.wandb.enabled:
        os.environ['WANDB_CACHE_DIR'] = get_local_dir(config.local_dirs)
        wandb.init(
            entity=config.wandb.entity,
            project=config.wandb.project,
            config=OmegaConf.to_container(config),
            dir=get_local_dir(config.local_dirs),
            name=config.exp_name,
        )

    TrainerClass = getattr(trainers, config.trainer)
    print(f'Creating trainer on process {rank} with world size {world_size}')
    trainer = TrainerClass(policy, config, config.seed, config.local_run_dir, reference_model=reference_model, rank=rank, world_size=world_size)
    del reference_model

    # Evaluation-only: no training iterator, optimizer, or checkpoint write.
    if config.get('eval_policy_archive') is not None:
        trainer.example_counter = int(trainer.policy._eval_checkpoint_step)
        trainer.policy.config.use_cache = False
        if trainer.reference_model is not None:
            trainer.reference_model.config.use_cache = False
            trainer.reference_model.eval()

        if not trainer.eval_batches:
            raise RuntimeError('No complete evaluation batches; reduce eval_batch_size')
        n_pairs = sum(batch['chosen_input_ids'].shape[0] for batch in trainer.eval_batches)
        print(f'Evaluating {n_pairs} preference pairs at checkpoint {trainer.example_counter}')
        metrics = trainer.evaluate()
        output_path = os.path.join(config.local_run_dir, 'eval_results.json')
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f'Evaluation results saved to {output_path}')
        return

    if config.precompute_reference_logps:
        trainer.precompute_reference_logps()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _raise_on_sigterm)

    try:
        trainer.train()
        final_metrics = trainer.evaluate() if config.do_final_eval else None
    except BaseException as e:
        # Covers crashes, Ctrl+C and SIGTERM during training or the final evaluation.
        trainer.emergency_save(e)
        raise

    if not config.debug:
        trainer.checkpoint(os.path.join(config.local_run_dir, 'LATEST'), reason='final', metrics=final_metrics)


def build_models(config: DictConfig) -> Tuple[nn.Module, Optional[nn.Module]]:
    print('building policy')
    model_kwargs = {'device_map': 'balanced'} if config.trainer == 'BasicTrainer' else {}
    policy_dtype = getattr(torch, config.model.policy_dtype)
    policy = transformers.AutoModelForCausalLM.from_pretrained(
        config.model.name_or_path, cache_dir=get_local_dir(config.local_dirs), low_cpu_mem_usage=True, torch_dtype=policy_dtype, **model_kwargs)
    disable_dropout(policy)
    if config.trainer == 'BasicTrainer' and config.activation_checkpointing:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False

    if config.loss.name in {'dpo', 'ipo'}:
        print('building reference model')
        reference_model_dtype = getattr(torch, config.model.reference_dtype)
        reference_model = transformers.AutoModelForCausalLM.from_pretrained(
            config.model.name_or_path, cache_dir=get_local_dir(config.local_dirs), low_cpu_mem_usage=True, torch_dtype=reference_model_dtype, **model_kwargs)
        disable_dropout(reference_model)
    else:
        reference_model = None

    if config.model.archive is not None:
        state_dict = torch.load(config.model.archive, map_location='cpu')
        step, metrics = state_dict['step_idx'], state_dict['metrics']
        print(f'loading pre-trained weights at step {step} from {config.model.archive} with metrics {json.dumps(metrics, indent=2)}')
        policy.load_state_dict(state_dict['state'])
        if reference_model is not None:
            reference_model.load_state_dict(state_dict['state'])
        print('loaded pre-trained weights')
        del state_dict

    # Keep the original SFT reference; replace only the policy.
    if config.get('eval_policy_archive') is not None:
        checkpoint = torch.load(config.eval_policy_archive, map_location='cpu')
        policy.load_state_dict(checkpoint['state'])
        policy._eval_checkpoint_step = int(checkpoint['step_idx'])
        print(f'Evaluating policy from {config.eval_policy_archive} at step {policy._eval_checkpoint_step}')
        del checkpoint

    return policy, reference_model


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(config: DictConfig):
    """Main entry point for training. Validates config, creates/initializes model(s), and kicks off worker process(es)."""

    # Resolve hydra references, e.g. so we don't re-compute the run directory
    OmegaConf.resolve(config)

    missing_keys: Set[str] = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    if config.get('eval_policy_archive') is not None:
        if config.trainer != 'BasicTrainer' or config.loss.name not in {'dpo', 'ipo'}:
            raise ValueError('Standalone preference evaluation requires BasicTrainer and DPO/IPO')
        if config.model.archive is None:
            raise ValueError('model.archive must point to the original SFT reference checkpoint')
        if config.precompute_reference_logps or config.sample_during_eval:
            raise ValueError('Standalone evaluation requires precompute_reference_logps=false and sample_during_eval=false')
        if os.path.realpath(config.model.archive) == os.path.realpath(config.eval_policy_archive):
            print('WARNING: policy and reference checkpoints are identical; reward margins will normally be zero')

    if config.precompute_reference_logps and (
        config.trainer != 'BasicTrainer'
        or config.loss.name not in {'dpo', 'ipo'}
        or config.sample_during_eval
    ):
        raise ValueError('precompute_reference_logps requires BasicTrainer, DPO or IPO, and sample_during_eval=false')

    if config.eval_every is not None and config.eval_every % config.batch_size != 0:
        print('WARNING: eval_every must be divisible by batch_size')
        print('Setting eval_every to', config.eval_every - config.eval_every % config.batch_size)
        config.eval_every = config.eval_every - config.eval_every % config.batch_size

    if config.save_every is not None:
        if config.save_every < config.batch_size:
            raise ValueError(f'save_every ({config.save_every}) must be at least batch_size ({config.batch_size})')
        if config.save_every % config.batch_size != 0:
            print('WARNING: save_every must be divisible by batch_size')
            print('Setting save_every to', config.save_every - config.save_every % config.batch_size)
            config.save_every = config.save_every - config.save_every % config.batch_size

    if 'FSDP' in config.trainer and config.fsdp_port is None:
        free_port = get_open_port()
        print('no FSDP port specified; using open port for FSDP:', free_port)
        config.fsdp_port = free_port

    print(OmegaConf.to_yaml(config))

    config_path = os.path.join(config.local_run_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        OmegaConf.save(config, f)

    print('=' * 80)
    print(f'Writing to {socket.gethostname()}:{config.local_run_dir}')
    print('=' * 80)

    os.environ['XDG_CACHE_HOME'] = get_local_dir(config.local_dirs)

    if config.precompute_reference_logps:
        # The worker owns the reference so the trainer can free it before training.
        print('starting single-process worker')
        worker_main(0, 1, config)
        return

    policy, reference_model = build_models(config)
    if 'FSDP' in config.trainer:
        world_size = torch.cuda.device_count()
        print('starting', world_size, 'processes for FSDP training')
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        print(f'setting RLIMIT_NOFILE soft limit to {hard} from {soft}')

        if world_size == 1:
            worker_main(0, 1, config, policy, reference_model)
        else:
            mp.spawn(worker_main, nprocs=world_size, args=(world_size, config, policy, reference_model), join=True)
    else:
        print('starting single-process worker')
        worker_main(0, 1, config, policy, reference_model)


if __name__ == '__main__':
    main()
