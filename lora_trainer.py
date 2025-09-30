import os
import time
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    get_scheduler
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.utils import get_peft_model_state_dict
import bitsandbytes as bnb
from tqdm import tqdm


@dataclass
class LoRAConfig:
    """Configuration for LoRA parameters"""
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: List[str] = None  # Model-specific, e.g., ["q_proj", "v_proj"] for LLaMA
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    """Configuration for training parameters"""
    model_name_or_path: str = "decapoda-research/llama-7b-hf"
    dataset_path: str = "./processed_dataset"
    output_dir: str = "./lora_results"
    checkpoint_dir: str = "./checkpoints"

    # Training hyperparameters
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05

    # GPU memory management
    load_in_4bit: bool = True
    use_gradient_checkpointing: bool = True
    fp16: bool = True
    max_grad_norm: float = 0.3

    # Logging and checkpointing
    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None

    # Monitoring
    report_to: str = "tensorboard"
    logging_dir: str = "./logs"


class LoRATrainingModule:
    def __init__(self, lora_config: LoRAConfig, training_config: TrainingConfig):
        """Initialize LoRA training module with configurations"""
        self.lora_config = lora_config
        self.training_config = training_config

        # Set up directories
        self._setup_directories()

        # Device configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_gpus = torch.cuda.device_count()
        print(f"Using device: {self.device} (Number of GPUs: {self.num_gpus})")

        # Initialize components
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.lr_scheduler = None
        self.train_dataloader = None
        self.writer = SummaryWriter(log_dir=self.training_config.logging_dir)

        # Training state
        self.global_step = 0
        self.start_epoch = 0

    def _setup_directories(self) -> None:
        """Create necessary directories for training"""
        os.makedirs(self.training_config.output_dir, exist_ok=True)
        os.makedirs(self.training_config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.training_config.logging_dir, exist_ok=True)

    def load_model_and_tokenizer(self) -> None:
        """Load base model, tokenizer, and configure LoRA"""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.training_config.model_name_or_path
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model with memory efficiency
        model_kwargs = {
            "device_map": "auto",
            "load_in_4bit": self.training_config.load_in_4bit,
            "quantization_config": bnb.QuantizationConfig(
                load_in_4bit=self.training_config.load_in_4bit,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            ),
            "torch_dtype": torch.float16,
        }

        self.model = AutoModelForCausalLM.from_pretrained(
            self.training_config.model_name_or_path,
            **model_kwargs
        )

        # Prepare model for efficient training
        self.model = prepare_model_for_kbit_training(
            self.model,
            use_gradient_checkpointing=self.training_config.use_gradient_checkpointing
        )

        # Configure gradient checkpointing if enabled
        if self.training_config.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False  # Disable cache for checkpointing

        # Apply LoRA configuration
        peft_config = LoraConfig(
            r=self.lora_config.rank,
            lora_alpha=self.lora_config.alpha,
            target_modules=self.lora_config.target_modules,
            lora_dropout=self.lora_config.dropout,
            bias=self.lora_config.bias,
            task_type=self.lora_config.task_type,
        )

        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()  # Show trainable params (should be small for LoRA)

    def prepare_dataset(self) -> None:
        """Prepare training dataset (simplified example)"""
        # In practice, you'd load your processed dataset here
        # This is a placeholder to demonstrate the structure
        from datasets import load_dataset

        # Load and preprocess dataset
        dataset = load_dataset("json", data_files=os.path.join(self.training_config.dataset_path, "train.json"))
        dataset = dataset["train"].train_test_split(test_size=0.1)

        # Tokenize function
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=512,
                padding="max_length",
                return_tensors="pt"
            )

        # Tokenize dataset
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        # Create dataloader
        self.train_dataloader = DataLoader(
            tokenized_dataset["train"],
            batch_size=self.training_config.per_device_train_batch_size,
            collate_fn=data_collator,
            shuffle=True
        )

        # For demonstration - could also create validation dataloader
        self.val_dataloader = DataLoader(
            tokenized_dataset["test"],
            batch_size=self.training_config.per_device_train_batch_size,
            collate_fn=data_collator
        )

    def configure_optimizer_and_scheduler(self) -> None:
        """Configure optimizer and learning rate scheduler"""
        # Use 8-bit optimizer for memory efficiency
        self.optimizer = bnb.optim.Adam8bit(
            self.model.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )

        # Calculate total training steps
        total_train_steps = (
                len(self.train_dataloader)
                * self.training_config.num_train_epochs
                // self.training_config.gradient_accumulation_steps
        )

        # Calculate warmup steps
        warmup_steps = int(total_train_steps * self.training_config.warmup_ratio)

        # Configure scheduler
        self.lr_scheduler = get_scheduler(
            name=self.training_config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_train_steps
        )

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load training checkpoint to resume training"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Resuming training from checkpoint: {checkpoint_path}")

        # Load checkpoint components
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load model state (LoRA adapters)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        # Load optimizer and scheduler states
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Restore training state
        self.start_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]

        print(f"Restored state - Epoch: {self.start_epoch}, Global step: {self.global_step}")

    def save_checkpoint(self, epoch: int, loss: float) -> None:
        """Save training checkpoint"""
        checkpoint_path = os.path.join(
            self.training_config.checkpoint_dir,
            f"checkpoint_epoch_{epoch}_step_{self.global_step}.pt"
        )

        # Save only necessary components to reduce checkpoint size
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": get_peft_model_state_dict(self.model),  # Only save LoRA adapters
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.lr_scheduler.state_dict(),
            "loss": loss,
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to: {checkpoint_path}")

        # Clean up old checkpoints if we've exceeded the limit
        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints to stay within save limit"""
        checkpoints = [
            f for f in os.listdir(self.training_config.checkpoint_dir)
            if f.startswith("checkpoint") and f.endswith(".pt")
        ]

        # Sort checkpoints by step number
        checkpoints.sort(
            key=lambda x: int(x.split("_")[-1].replace(".pt", "")),
            reverse=True
        )

        # Remove excess checkpoints
        if len(checkpoints) > self.training_config.save_total_limit:
            for checkpoint in checkpoints[self.training_config.save_total_limit:]:
                os.remove(os.path.join(self.training_config.checkpoint_dir, checkpoint))
                print(f"Removed old checkpoint: {checkpoint}")

    def train(self) -> None:
        """Main training loop"""
        # Initialize components if not already initialized
        if self.model is None:
            self.load_model_and_tokenizer()
        if self.train_dataloader is None:
            self.prepare_dataset()
        if self.optimizer is None:
            self.configure_optimizer_and_scheduler()

        # Resume from checkpoint if specified
        if self.training_config.resume_from_checkpoint:
            self.load_checkpoint(self.training_config.resume_from_checkpoint)

        # Training loop
        self.model.train()
        scaler = torch.cuda.amp.GradScaler(enabled=self.training_config.fp16)

        for epoch in range(self.start_epoch, self.training_config.num_train_epochs):
            epoch_start_time = time.time()
            total_loss = 0.0
            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}/{self.training_config.num_train_epochs}"
            )

            for step, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}

                # Forward pass with mixed precision
                with torch.cuda.amp.autocast(enabled=self.training_config.fp16):
                    outputs = self.model(**batch)
                    loss = outputs.loss / self.training_config.gradient_accumulation_steps

                # Backward pass
                scaler.scale(loss).backward()
                total_loss += loss.item() * self.training_config.gradient_accumulation_steps

                # Gradient accumulation
                if (step + 1) % self.training_config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if self.training_config.max_grad_norm > 0:
                        scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.training_config.max_grad_norm
                        )

                    # Optimizer step
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                    # Update global step
                    self.global_step += 1

                    # Log training progress
                    if self.global_step % self.training_config.logging_steps == 0:
                        avg_loss = total_loss / self.training_config.logging_steps
                        current_lr = self.lr_scheduler.get_last_lr()[0]

                        # Log to TensorBoard
                        self.writer.add_scalar("train/loss", avg_loss, self.global_step)
                        self.writer.add_scalar("train/learning_rate", current_lr, self.global_step)

                        # Print progress
                        progress_bar.set_postfix({
                            "loss": f"{avg_loss:.4f}",
                            "lr": f"{current_lr:.6f}",
                            "step": self.global_step
                        })

                        total_loss = 0.0

                    # Save checkpoint
                    if self.global_step % self.training_config.save_steps == 0:
                        self.save_checkpoint(epoch, loss.item())

            # End of epoch
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch {epoch + 1} completed in {epoch_time:.2f} seconds")

            # Optional: Run validation
            self._run_validation(epoch)

        # Save final model
        self.model.save_pretrained(self.training_config.output_dir)
        self.tokenizer.save_pretrained(self.training_config.output_dir)
        print(f"Training completed. Final model saved to {self.training_config.output_dir}")

    def _run_validation(self, epoch: int) -> None:
        """Run validation loop (simplified)"""
        self.model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validation"):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with torch.cuda.amp.autocast(enabled=self.training_config.fp16):
                    outputs = self.model(**batch)
                    loss = outputs.loss
                    val_loss += loss.item()

        avg_val_loss = val_loss / len(self.val_dataloader)
        self.writer.add_scalar("val/loss", avg_val_loss, epoch)
        print(f"Validation loss: {avg_val_loss:.4f}")

        self.model.train()  # Return to training mode


# Example usage
if __name__ == "__main__":
    # Configure LoRA parameters
    lora_config = LoRAConfig(
        rank=16,
        alpha=32,
        dropout=0.05,
        # Target modules specific to LLaMA - adjust for other models
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    )

    # Configure training parameters
    training_config = TrainingConfig(
        model_name_or_path="decapoda-research/llama-7b-hf",
        output_dir="./lora_llama_results",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=5,
        save_steps=50,
        load_in_4bit=True,
        use_gradient_checkpointing=True,
        fp16=True
    )

    # Initialize and run trainer
    trainer = LoRATrainingModule(lora_config, training_config)
    trainer.train()
