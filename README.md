# DrDPO

## What is this repo?

This repo includes a reference implementation of the Dr. DPO algorithm for training language models from preference data, as described in the paper `Towards Robust Alignment of Language Models: Distributionally Robustifying Direct Preference Optimization`

The DrDPO pipeline has two stages:

1. Run supervised fine-tuning (SFT) on the dataset(s) of interest.
2. Run preference learning on the model from step 1, using preference data (ideally from the same distribution as the SFT examples).

The files in this repo are:
- `train.py`: the main entry point for training (either SFT or DrDPO preference-based training)
- `trainers.py`: the trainer classes (e.g., implementing the loop of learning as well as multi-GPU logic)
- `utils.py`: some convenience functions used by multiple other files
- `preference_datasets.py`: dataset processing logic for both SFT and DrDPO preference-based training; **this is where you'll need to make some additions to train on your own data**

## A complete example

Let's work through a complete example training pythia 2.8B on the Anthropic-HH dataset.

### Step 1: Set up environment

First, create a virtualenv and install the dependencies. Python 3.8+ is recommended.
```sh
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### Step 2: Run SFT

We'll take advantage of FSDP's mixed precision in bfloat16 to speed up training; we usually see about a 50% speedup. By default, SFT will run for a single epoch over a mixture of the selected datasets. Datasets will be downloaded on the fly and cached locally.
```sh
python -u train.py model=pythia28 datasets=[hh] loss=sft exp_name=anthropic_drdpo_pythia28 gradient_accumulation_steps=2 batch_size=64 eval_batch_size=32 trainer=FSDPTrainer sample_during_eval=false model.fsdp_policy_mp=bfloat16
```
> Note: this command is run on a machine with 4 80GB A100s; on this hardware, SFT takes about 1hr 30min. If you have less compute available, you might need to increase the number of gradient accumulation steps, and SFT will take longer.

### Step 3: Run DrDPO

Check either wandb (if enabled, it is by default) or your output log to find the local run directory. To run DrDPO, you'll need the path to the final weights, which will look something like `/some/cache/dir/YOUR_USERNAME/pythia28_hh_sft_bf16_2023-06-21_16-58-17_973996/LATEST/policy.pt`. The `LATEST` directory contains the final set of weights from the end of training.
```sh
python -u train.py model=pythia28 datasets=[hh] loss=dpo loss.beta=0.1 exp_name=anthropic_drdpo_pythia28 gradient_accumulation_steps=2 batch_size=64 eval_batch_size=32 trainer=FSDPTrainer sample_during_eval=false model.fsdp_policy_mp=bfloat16 model.archive=/path/to/archive/from/sft/LATEST/policy.pt loss.mode_loss=DrDPO loss.mode_weight=1.0 
```
In the context of a label flipping setting, the only requisites are modifying the `datasets` and specifying the flipping proportion, denoted as `noise_rate`. For illustrative purposes, let's consider a `noise_rate` of 0.2 as an example:
```sh
python -u train.py model=pythia28 datasets=[hh_pairwise_noise] loss=dpo loss.beta=0.1 exp_name=anthropic_drdpo_pythia28 gradient_accumulation_steps=2 batch_size=64 eval_batch_size=32 trainer=FSDPTrainer sample_during_eval=false model.fsdp_policy_mp=bfloat16 model.archive=/path/to/archive/from/sft/LATEST/policy.pt loss.mode_loss=DrDPO loss.mode_weight=1.0 noise_rate=0.2
```

On 4 80GB A100s, DrDPO training took about 2hrs 45min.

## Key Implementation Details:

Owing to their straightforward structures, these loss functions can be implemented concisely within a few lines of code:

```python
# losses: batch size (loss of each pair)
# loss_config.mode_weight: $\beta^'$ in the paper
if loss_config.mode_loss == "DrDPO":
    return - loss_config.mode_weight * torch.log(torch.mean(torch.exp( - losses / loss_config.mode_weight))), metrics
else:
    return losses.mean(), metrics
```

## Acknowledgement
The project is built upon [DPO](https://github.com/eric-mitchell/direct-preference-optimization)
## SHP baseline on Renku

Run from a GPU session or job with the SHP dataset mounted at `datasets/SHP`
and the shared storage mounted at `output`. The script uses the existing
`output/shp_filtered_100k` training sample and
`output/shp_sft_pythia14/LATEST/policy.pt` SFT checkpoint.

```sh
bash train_dpo_shp.sh 0.0 smoke optimizer=RMSprop loss.mode_loss=mean
bash train_dpo_shp.sh 0.3 smoke optimizer=RMSprop loss.mode_loss=DrDPO loss.mode_weight=1.0
```

The launcher precomputes the frozen reference's chosen and rejected log probabilities
for train and test, keeps the scores in CPU memory for the run, and releases the
reference model before RMSprop starts. In each smoke log, check that CUDA
allocation drops on the `Reference log-probs ready` line and that
`eval after 16` shows the final metrics.

After the smoke runs pass, run the four conditions with the same settings.

```sh
bash train_dpo_shp.sh 0.0 full
bash train_dpo_shp.sh 0.3 full
bash train_dpo_shp.sh 0.0 full loss.mode_loss=DrDPO loss.mode_weight=1.0
bash train_dpo_shp.sh 0.3 full loss.mode_loss=DrDPO loss.mode_weight=1.0
```

The smoke run trains on 16 pairs and evaluates on 8. Full runs train for one
epoch and evaluate the final model on the filtered official SHP test split, with
its original labels. Check `rewards_eval/accuracies` in `train.log` under the
run directory printed at startup. For 30% noise, the training loader flips
exactly 30,000 of the 100,000 pairs with the default seed. Use the same seed and
saved training sample for DPO and Dr. DPO.

Checkpoints are written to a temporary file, read back and verified, then
renamed into place; a failed write is retried and then reported as
`CHECKPOINT FAILED` instead of leaving a truncated file. The launcher saves the
policy every 20,000 examples to `<run_dir>/checkpoint-periodic` (overwritten
each time; change with `save_every=...`, disable with `save_every=null`). If
training or the final evaluation fails, or the process receives SIGTERM or
Ctrl+C, it tries to save the current policy to `<run_dir>/checkpoint-error`.
Each complete checkpoint directory has a `checkpoint_info.json`, written last,
with the step, reason and file sizes. Add `save_optimizer_state=true` to include
optimizer and scheduler state in these intermediate checkpoints. Training
cannot resume from them yet.

The default microbatch contains two pairs. If you reuse this launcher for
Dr. DPO with `loss.mode_loss=DrDPO loss.mode_weight=1.0`, keep at least two
pairs per microbatch so the loss can reweight pairs relative to one another.
