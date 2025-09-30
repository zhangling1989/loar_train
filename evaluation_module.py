import os
import time
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Callable, Optional
from dataclasses import dataclass
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.functional import pairwise_cosine_similarity
import clip
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import stats


# ----------------------------
# Configuration Classes
# ----------------------------
@dataclass
class EvaluationConfig:
    """Configuration for evaluation parameters"""
    batch_size: int = 32
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    metrics: List[str] = None  # None = compute all metrics
    real_data_dir: str = "./data/real"  # Directory with real images
    caption_file: str = "./data/captions.json"  # JSON with image-caption pairs
    results_dir: str = "./evaluation_results"
    image_size: Tuple[int, int] = (299, 299)  # For FID (InceptionV3 input size)
    num_samples: Optional[int] = None  # Limit evaluation to N samples (None = all)

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["fid", "clip_score", "inference_time", "memory_usage", "throughput"]
        os.makedirs(self.results_dir, exist_ok=True)


# ----------------------------
# Dataset Classes
# ----------------------------
class ImageCaptionDataset(Dataset):
    """Dataset for image-caption pairs"""

    def __init__(self, image_dir: str, caption_file: str, transform=None):
        self.image_dir = image_dir
        self.transform = transform

        # Load captions (format: {image_filename: caption})
        with open(caption_file, "r") as f:
            self.captions = json.load(f)

        self.image_filenames = list(self.captions.keys())

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Load image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Get caption
        caption = self.captions[img_name]

        return {
            "image": image,
            "caption": caption,
            "filename": img_name
        }


# ----------------------------
# Evaluation Module
# ----------------------------
class EvaluationModule:
    def __init__(self, config: EvaluationConfig):
        """Initialize evaluation module with configuration"""
        self.config = config
        self.device = torch.device(config.device)

        # Initialize metric components
        self.fid = FrechetInceptionDistance(feature=64).to(self.device)
        self.clip_model, self.clip_preprocess = clip.load("ViT-L/14", device=self.device)

        # Image transformation for FID
        self.fid_transform = torch.nn.Sequential(
            torch.nn.Resize(config.image_size),
            torch.nn.ConvertImageDtype(torch.float32),
            torch.nn.Lambda(lambda x: x * 2.0 - 1.0)  # Normalize to [-1, 1]
        )

        # Load datasets
        self.real_dataset = self._load_real_dataset()

    def _load_real_dataset(self) -> Dataset:
        """Load dataset with real images for comparison"""
        return ImageCaptionDataset(
            image_dir=self.config.real_data_dir,
            caption_file=self.config.caption_file,
            transform=self.fid_transform
        )

    def _preprocess_for_clip(self, images: torch.Tensor) -> torch.Tensor:
        """Preprocess images for CLIP model"""
        # Resize to CLIP's expected size (224x224 for ViT-L/14)
        clip_transform = torch.nn.Resize((224, 224))
        return clip_transform(images)

    def compute_fid(self, generated_images: torch.Tensor) -> float:
        """
        Compute Fréchet Inception Distance between real and generated images

        Args:
            generated_images: Tensor of generated images (batch, 3, H, W)

        Returns:
            FID score (lower is better)
        """
        # Preprocess generated images
        generated_processed = self.fid_transform(generated_images).to(self.device)

        # Get real images batch (matching size of generated batch)
        real_indices = torch.randint(0, len(self.real_dataset), (generated_images.shape[0],))
        real_images = torch.stack([self.real_dataset[i]["image"] for i in real_indices]).to(self.device)

        # Update FID buffer
        self.fid.update(real_images, real=True)
        self.fid.update(generated_processed, real=False)

        # Compute and reset FID (for independent batch comparisons)
        fid_score = self.fid.compute().item()
        self.fid.reset()

        return fid_score

    def compute_clip_score(self, images: torch.Tensor, captions: List[str]) -> float:
        """
        Compute CLIP score (similarity between image and caption)

        Args:
            images: Tensor of images (batch, 3, H, W)
            captions: List of corresponding captions

        Returns:
            Average CLIP score (higher is better)
        """
        # Preprocess inputs
        images_processed = self._preprocess_for_clip(images).to(self.device)
        text_tokens = clip.tokenize(captions).to(self.device)

        # Get features
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images_processed)
            text_features = self.clip_model.encode_text(text_tokens)

        # Normalize features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute cosine similarity
        similarities = pairwise_cosine_similarity(image_features, text_features)
        clip_scores = torch.diag(similarities).mean().item()  # Mean of image-text pairs

        return clip_scores

    def compute_performance_metrics(self, model: Callable, prompts: List[str]) -> Dict:
        """
        Compute performance metrics (inference time, memory usage, throughput)

        Args:
            model: Function that generates images from prompts
            prompts: List of prompts to test with

        Returns:
            Dictionary of performance metrics
        """
        # Warm-up run to avoid initialization overhead
        model(prompts[:2])

        # Measure inference time
        start_time = time.time()
        with torch.no_grad():
            # Run with batch processing
            num_batches = (len(prompts) + self.config.batch_size - 1) // self.config.batch_size
            for i in range(num_batches):
                batch_prompts = prompts[i * self.config.batch_size: (i + 1) * self.config.batch_size]
                model(batch_prompts)

        total_time = time.time() - start_time

        # Measure memory usage
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(prompts[:self.config.batch_size])
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # Convert to GB

        # Calculate metrics
        num_samples = len(prompts)
        throughput = num_samples / total_time

        return {
            "inference_time": total_time / num_samples,  # Average per sample (seconds)
            "peak_memory_usage_gb": peak_memory,
            "throughput_samples_per_sec": throughput
        }

    def evaluate_model(self, model: Callable, model_name: str) -> Dict:
        """
        Evaluate a model using configured metrics

        Args:
            model: Function that generates images from prompts (input: List[str], output: torch.Tensor)
            model_name: Name for the model in results

        Returns:
            Dictionary of evaluation results
        """
        results = {"model_name": model_name, "timestamp": time.strftime("%Y%m%d-%H%M%S")}
        dataloader = DataLoader(
            self.real_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4
        )

        # Limit samples if specified
        samples_processed = 0
        fid_scores = []
        clip_scores = []

        # Get prompts from real dataset captions
        all_captions = [item["caption"] for item in self.real_dataset]
        if self.config.num_samples:
            all_captions = all_captions[:self.config.num_samples]

        print(f"Evaluating {model_name} on {len(all_captions)} samples...")

        # Compute performance metrics first
        if any(metric in self.config.metrics for metric in ["inference_time", "memory_usage", "throughput"]):
            print("Measuring performance metrics...")
            perf_metrics = self.compute_performance_metrics(model, all_captions)
            results.update(perf_metrics)

        # Compute quality metrics
        for batch in tqdm(dataloader, desc="Computing quality metrics"):
            captions = batch["caption"]
            batch_size = len(captions)

            # Generate images from captions
            generated_images = model(captions).to(self.device)

            # Compute FID if enabled
            if "fid" in self.config.metrics:
                fid = self.compute_fid(generated_images)
                fid_scores.append(fid)

            # Compute CLIP score if enabled
            if "clip_score" in self.config.metrics:
                clip_score = self.compute_clip_score(generated_images, captions)
                clip_scores.append(clip_score)

            # Stop if we've reached sample limit
            samples_processed += batch_size
            if self.config.num_samples and samples_processed >= self.config.num_samples:
                break

        # Aggregate quality metrics
        if "fid" in self.config.metrics:
            results["fid"] = np.mean(fid_scores)
        if "clip_score" in self.config.metrics:
            results["clip_score"] = np.mean(clip_scores)

        # Save results
        self._save_results(results)
        self._print_results_summary(results)

        return results

    def ab_test(self, model_a: Callable, model_a_name: str, model_b: Callable, model_b_name: str) -> Dict:
        """
        Perform A/B test between two models

        Args:
            model_a: First model to compare
            model_a_name: Name for model A
            model_b: Second model to compare
            model_b_name: Name for model B

        Returns:
            Dictionary with comparison results
        """
        print(f"Starting A/B test between {model_a_name} and {model_b_name}...")

        # Evaluate both models
        results_a = self.evaluate_model(model_a, model_a_name)
        results_b = self.evaluate_model(model_b, model_b_name)

        # Compare results
        comparison = {
            "model_a": model_a_name,
            "model_b": model_b_name,
            "metrics": {}
        }

        # Statistical comparison for quality metrics
        for metric in ["fid", "clip_score"]:
            if metric in results_a and metric in results_b:
                val_a = results_a[metric]
                val_b = results_b[metric]

                # Determine better model (lower is better for FID, higher for CLIP)
                if metric == "fid":
                    better = model_a_name if val_a < val_b else model_b_name
                    difference = abs(val_a - val_b)
                    significance = "significant" if difference > 5 else "minor"  # FID threshold
                else:  # clip_score
                    better = model_a_name if val_a > val_b else model_b_name
                    difference = abs(val_a - val_b)
                    significance = "significant" if difference > 0.1 else "minor"  # CLIP threshold

                comparison["metrics"][metric] = {
                    f"{model_a_name}": val_a,
                    f"{model_b_name}": val_b,
                    "better_model": better,
                    "difference": difference,
                    "significance": significance
                }

        # Compare performance metrics
        for metric in ["inference_time", "peak_memory_usage_gb", "throughput_samples_per_sec"]:
            if metric in results_a and metric in results_b:
                val_a = results_a[metric]
                val_b = results_b[metric]

                # Determine better model based on metric type
                if metric in ["inference_time", "peak_memory_usage_gb"]:
                    better = model_a_name if val_a < val_b else model_b_name  # Lower is better
                else:  # throughput
                    better = model_a_name if val_a > val_b else model_b_name  # Higher is better

                comparison["metrics"][metric] = {
                    f"{model_a_name}": val_a,
                    f"{model_b_name}": val_b,
                    "better_model": better
                }

        # Save and display comparison
        comparison_path = os.path.join(self.config.results_dir, f"ab_test_{model_a_name}_vs_{model_b_name}.json")
        with open(comparison_path, "w") as f:
            json.dump(comparison, f, indent=2)

        self._print_ab_test_summary(comparison)
        self._plot_ab_test_results(comparison)

        return comparison

    def _save_results(self, results: Dict) -> None:
        """Save evaluation results to JSON file"""
        filename = f"{results['model_name']}_eval_{results['timestamp']}.json"
        filepath = os.path.join(self.config.results_dir, filename)

        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {filepath}")

    def _print_results_summary(self, results: Dict) -> None:
        """Print formatted summary of evaluation results"""
        print("\n" + "=" * 50)
        print(f"Evaluation Summary for {results['model_name']}")
        print("=" * 50)

        if "fid" in results:
            print(f"FID Score: {results['fid']:.2f} (lower = better)")
        if "clip_score" in results:
            print(f"CLIP Score: {results['clip_score']:.4f} (higher = better)")
        if "inference_time" in results:
            print(f"Avg Inference Time: {results['inference_time']:.4f} sec per sample")
        if "peak_memory_usage_gb" in results:
            print(f"Peak Memory Usage: {results['peak_memory_usage_gb']:.2f} GB")
        if "throughput_samples_per_sec" in results:
            print(f"Throughput: {results['throughput_samples_per_sec']:.2f} samples/sec")
        print("=" * 50 + "\n")

    def _print_ab_test_summary(self, comparison: Dict) -> None:
        """Print formatted summary of A/B test results"""
        print("\n" + "=" * 60)
        print(f"A/B Test Results: {comparison['model_a']} vs {comparison['model_b']}")
        print("=" * 60)

        for metric, data in comparison["metrics"].items():
            print(f"\n{metric.upper()}:")
            for model, value in data.items():
                if model not in ["better_model", "difference", "significance"]:
                    print(f"  {model}: {value:.4f}")
            print(f"  Better model: {data['better_model']}")
            if "significance" in data:
                print(f"  Difference significance: {data['significance']}")

        print("=" * 60 + "\n")

    def _plot_ab_test_results(self, comparison: Dict) -> None:
        """Create visualization of A/B test results"""
        metrics = comparison["metrics"]
        metric_names = list(metrics.keys())
        model_a = comparison["model_a"]
        model_b = comparison["model_b"]

        # Create bar chart
        x = np.arange(len(metric_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))
        model_a_values = [metrics[m][model_a] for m in metric_names]
        model_b_values = [metrics[m][model_b] for m in metric_names]

        rects1 = ax.bar(x - width / 2, model_a_values, width, label=model_a)
        rects2 = ax.bar(x + width / 2, model_b_values, width, label=model_b)

        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45)
        ax.legend()
        ax.set_title(f"A/B Test Comparison: {model_a} vs {model_b}")

        # Save plot
        plot_path = os.path.join(
            self.config.results_dir,
            f"ab_test_{model_a}_vs_{model_b}.png"
        )
        plt.tight_layout()
        plt.savefig(plot_path)
        print(f"A/B test visualization saved to {plot_path}")


# ----------------------------
# Example Usage
# ----------------------------
if __name__ == "__main__":
    # Example: Dummy image generation model for testing
    class DummyImageModel:
        def __init__(self, noise_level: float = 0.1):
            self.noise_level = noise_level  # To simulate different model quality

        def __call__(self, prompts: List[str]) -> torch.Tensor:
            """Generate dummy images (noise with slight structure)"""
            batch_size = len(prompts)
            # Create dummy images with some structure + noise
            images = torch.ones((batch_size, 3, 256, 256)) * 0.5
            images += torch.randn_like(images) * self.noise_level
            return torch.clamp(images, 0, 1)


    # Configuration
    eval_config = EvaluationConfig(
        batch_size=16,
        num_samples=100,  # Use 100 samples for quick testing
        results_dir="./example_evaluation_results"
    )

    # Initialize evaluation module
    evaluator = EvaluationModule(eval_config)

    # Create two dummy models to compare (different quality)
    model_a = DummyImageModel(noise_level=0.2)  # Lower quality (more noise)
    model_b = DummyImageModel(noise_level=0.1)  # Higher quality (less noise)

    # Evaluate individual models
    evaluator.evaluate_model(model_a, "DummyModel_A")
    evaluator.evaluate_model(model_b, "DummyModel_B")

    # Perform A/B test
    evaluator.ab_test(
        model_a=model_a,
        model_a_name="DummyModel_A",
        model_b=model_b,
        model_b_name="DummyModel_B"
    )
