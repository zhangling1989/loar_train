# Build a Minimal LoRA Training Pipeline 

## Architecture diagram

Image: `./architecture.png`

Source File: `./architecture.pos` (open in Process On)

## Datasets

`./datasets/{train,test,val}`


## Task: Implement a simplified version of the designed system.Requirements:
1. Data Processing Module (1 hour)
  - Image preprocessing and validation
  - Caption generation (can use simple templates)
  - Dataset splitting and augmentation
  - Quality filtering (basic checks)

  `in ./simplified_data_processor.py`

2. Training Module (1.5 hours)
  - LoRA training script with configurable parameters
  - Basic GPU memory management
  - Model checkpointing and resuming
  - Training progress monitoring

  `in ./lora_trainer.py`

3. Evaluation Module (30 minutes)
  - Model quality assessment (FID, CLIP score, or similar)
  - Performance metrics collection
  - Basic A/B testing framework

  `in ./evaluation_module.py`

4. API Layer (30 minutes)
  - REST API for training management
  - Health check endpoints
  - Basic error handling and logging

  `in ./api.py`
  
## Docker

Dockerfile dir:
`./docker/Dockerfile`


## API Docs

- Run api.py
- open `http://localhost:8000`

## Distributed Train

DDP  （One Computer）
```shell
torchrun  --standalone --nnodes=1 --nproc-per-node=8  src/train.py \
--stage sft \
--model_name_or_path meta-llama/Meta-Llama-3-8B-Instruct  \
--do_train \
--dataset alpaca_en_demo \
--template llama3 \
--finetuning_type lora \
--output_dir  saves/llama3-8b/lora/ \
--overwrite_cache \
--per_device_train_batch_size 1 \
--gradient_accumulation_steps 8 \
--lr_scheduler_type cosine \
--logging_steps 100 \
--save_steps 500 \
--learning_rate 1e-4 \
--num_train_epochs 2.0 \
--plot_loss \
--bf16
```

DDP  （Muilt Computer）
```shell
torchrun --master_port 29500 --nproc_per_node=8 --nnodes=2 --node_rank=0  \
--master_addr=192.168.0.1  train.py
torchrun --master_port 29500 --nproc_per_node=8 --nnodes=2 --node_rank=1  \
--master_addr=192.168.0.1  train.py

```
