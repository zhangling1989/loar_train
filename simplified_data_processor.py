import os
import random
import shutil
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import logging
from typing import List, Dict, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("category_processor")


class CategoryDataProcessor:
    def __init__(self, input_dir: str, output_dir: str):
        """
        Initialize processor for architecture, art, and graphic design images

        Args:
            input_dir: Directory containing raw images
            output_dir: Directory for processed data
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.categories = ["architecture", "art", "graphic-design"]
        self.valid_extensions = ('.jpg', '.jpeg', '.png')

        # Create directory structure
        self._create_directories()

        # Category-specific caption templates
        self._init_caption_templates()

        # Category-specific keywords for captions
        self._init_keywords()

    def _create_directories(self) -> None:
        """Create output directories with category subfolders"""
        base_splits = ["train", "val", "test", "rejected"]
        for split in base_splits:
            split_path = os.path.join(self.output_dir, split)
            os.makedirs(split_path, exist_ok=True)

            # Create category subfolders for main splits
            if split != "rejected":
                for cat in self.categories:
                    os.makedirs(os.path.join(split_path, cat), exist_ok=True)

    def _init_caption_templates(self) -> None:
        """Initialize category-specific caption templates"""
        self.caption_templates = {
            "architecture": [
                "A {style} {structure} with {feature} details.",
                "Exterior view of {structure} in {style} style.",
                "{structure} made of {material} with {feature}.",
                "Architectural {view} of {structure}'s {feature}."
            ],
            "art": [
                "{style} {medium} depicting {subject}.",
                "A {medium} of {subject} in {style_art} style.",
                "{style} artwork featuring {subject} created with {medium}.",
                "Close-up of {medium} showing {subject} in {style} style."
            ],
            "graphic-design": [
                "{purpose} design with {element} and {color} colors.",
                "Graphic {purpose} featuring {element} in {layout} layout.",
                "{style_gd} {purpose} design using {element} elements.",
                "Digital {purpose} with {element} and {color} palette."
            ]
        }

    def _init_keywords(self) -> None:
        """Initialize category-specific keywords for caption generation"""
        self.keywords = {
            # Architecture keywords
            "style": ["modern", "classical", "gothic", "minimalist", "brutalist"],
            "structure": ["building", "house", "skyscraper", "museum", "bridge"],
            "feature": ["arched windows", "column details", "facade patterns", "roof design", "entrance"],
            "material": ["concrete", "glass", "stone", "steel", "brick"],
            "view": ["front", "side", "aerial", "detail", "full"],

            # Art keywords
            "medium": ["painting", "drawing", "sculpture", "print", "digital art"],
            "subject": ["landscape", "portrait", "abstract forms", "still life", "mythological scene"],
            "style_art": ["impressionist", "cubist", "surrealist", "realist", "expressionist"],

            # Graphic design keywords
            "purpose": ["poster", "logo", "brochure", "website", "advertisement"],
            "element": ["typography", "icons", "photography", "geometric shapes", "patterns"],
            "color": ["vibrant", "pastel", "monochromatic", "high-contrast", "earth-tone"],
            "layout": ["grid-based", "asymmetric", "minimalist", "dynamic", "balanced"],
            "style_gd": ["retro", "modern", "vintage", "futuristic", "minimalist"]
        }

    def preprocess_and_validate(self) -> List[Dict]:
        """
        Preprocess images and validate quality with category-specific checks

        Returns:
            List of dictionaries containing valid image metadata
        """
        valid_images = []
        # for sub_dir in self.categories:
        for filename in os.listdir(self.input_dir):
                if not filename.lower().endswith(self.valid_extensions):
                    logger.warning(f"Skipping non-image file: {filename}")
                    continue

                img_path = os.path.join(self.input_dir, filename)

                try:
                    with Image.open(img_path) as img:
                        # Basic validation
                        if not self._validate_image(img, filename):
                            continue

                        # Preprocess image
                        processed_img = self._preprocess_image(img)

                        # Determine category
                        category = self._determine_category(img, filename)

                        # Save temporarily and store metadata
                        temp_path = os.path.join(self.output_dir, f"temp_{filename}")
                        processed_img.save(temp_path)

                        valid_images.append({
                            "filename": filename,
                            "path": temp_path,
                            "category": category,
                            "width": processed_img.width,
                            "height": processed_img.height
                        })

                except Exception as e:
                    self._reject_image(img_path, filename, f"Processing error: {str(e)}")

        logger.info(f"Preprocessing complete. Found {len(valid_images)} valid images.")
        return valid_images

    def _validate_image(self, img: Image.Image, filename: str) -> bool:
        """Validate image quality with category-agnostic checks"""
        width, height = img.size

        # Minimum resolution check (higher for these visual categories)
        if width < 300 or height < 300:
            self._reject_image(img.fp.name, filename, "Image too small (min 300x300)")
            return False

        # Check for valid color modes
        if img.mode not in ["RGB", "RGBA"]:
            self._reject_image(img.fp.name, filename, f"Unsupported mode: {img.mode}")
            return False

        # Check for blurriness (critical for visual categories)
        if self._is_blurry(img):
            self._reject_image(img.fp.name, filename, "Image is too blurry")
            return False

        return True

    def _preprocess_image(self, img: Image.Image) -> Image.Image:
        """Standardize image processing"""
        # Convert to RGB
        if img.mode == "RGBA":
            img = img.convert("RGB")

        # Resize to max 1024px on longest side (preserve aspect ratio)
        max_dim = 1024
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        return img

    def _determine_category(self, img: Image.Image, filename: str) -> str:
        """Determine category using filename clues and simple image analysis"""
        # Check filename for explicit category clues first
        filename_lower = filename.lower()
        for cat in self.categories:
            if cat.replace("-", "") in filename_lower:
                return cat

        # Simple image analysis for category determination
        img_array = np.array(img)

        # Architecture tends to have strong horizontal/vertical lines
        if self._has_strong_lines(img):
            return "architecture"

        # Graphic design often has solid color blocks and high contrast
        if self._has_solid_blocks(img_array):
            return "graphic-design"

        # Default to art if no other category matches
        return "art"

    def _is_blurry(self, img: Image.Image, threshold: float = 150.0) -> bool:
        """Check if image is blurry using Laplacian variance"""
        gray = img.convert("L")
        laplacian = np.array(gray.filter(ImageFilter.Laplacian))
        return np.var(laplacian) < threshold

    def _has_strong_lines(self, img: Image.Image) -> bool:
        """Detect strong architectural lines"""
        gray = img.convert("L")
        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_array = np.array(edges)
        edge_density = np.mean(edge_array > 0)
        return edge_density > 0.15  # Higher edge density indicates structured lines

    def _has_solid_blocks(self, img_array: np.ndarray) -> bool:
        """Detect solid color blocks typical in graphic design"""
        # Check color variance in local regions
        block_size = 32
        variance_threshold = 500  # Lower variance = more solid color
        solid_blocks = 0
        total_blocks = 0

        for i in range(0, img_array.shape[0], block_size):
            for j in range(0, img_array.shape[1], block_size):
                block = img_array[i:i + block_size, j:j + block_size]
                if block.size == 0:
                    continue
                total_blocks += 1
                block_var = np.var(block)
                if block_var < variance_threshold:
                    solid_blocks += 1

        return (solid_blocks / total_blocks) > 0.3 if total_blocks > 0 else False

    def _reject_image(self, src_path: str, filename: str, reason: str) -> None:
        """Move rejected image to rejected folder"""
        dest_path = os.path.join(self.output_dir, "rejected", filename)
        shutil.move(src_path, dest_path)
        logger.info(f"Rejected {filename}: {reason}")

    def generate_captions(self, image_data: List[Dict]) -> List[Dict]:
        """Generate category-specific captions using templates"""
        for img in image_data:
            category = img["category"]
            templates = self.caption_templates[category]

            # Select random template and fill with appropriate keywords
            template = random.choice(templates)
            caption = template.format(**{
                key: random.choice(self.keywords[key])
                for key in self.keywords
                if f"{{{key}}}" in template
            })

            img["caption"] = caption

        return image_data

    def split_dataset(self, image_data: List[Dict], ratios: Tuple[float, float, float] = (0.7, 0.2, 0.1)) -> Dict:
        """Split dataset into train/val/test while preserving category balance"""
        # Group images by category
        by_category = {cat: [] for cat in self.categories}
        for img in image_data:
            by_category[img["category"]].append(img)

        # Split each category separately
        splits = {"train": [], "val": [], "test": []}
        for cat, items in by_category.items():
            if not items:
                continue
            random.shuffle(items)
            total = len(items)

            # Calculate split indices
            train_end = int(total * ratios[0])
            val_end = train_end + int(total * ratios[1])

            # Assign to splits
            splits["train"].extend(items[:train_end])
            splits["val"].extend(items[train_end:val_end])
            splits["test"].extend(items[val_end:])

        # Move files to final directories
        for split, items in splits.items():
            for item in items:
                dest_dir = os.path.join(self.output_dir, split, item["category"])
                dest_path = os.path.join(dest_dir, item["filename"])
                shutil.move(item["path"], dest_path)
                item["path"] = dest_path

        logger.info(
            f"Dataset split - Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
        return splits

    def augment_training_data(self, dataset: Dict, augment_count: int = 1) -> None:
        """Apply category-specific data augmentation"""
        if "train" not in dataset:
            logger.warning("No training data available for augmentation")
            return

        # Define category-specific augmentation functions
        def augment_architecture(img: Image.Image) -> Image.Image:
            """Augment architecture images (preserve structural integrity)"""
            if random.random() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() > 0.7:
                # Small rotations to preserve straight lines
                img = img.rotate(random.uniform(-3, 3), expand=True)
            return img

        def augment_art(img: Image.Image) -> Image.Image:
            """Augment art images (allow more visual variation)"""
            if random.random() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() > 0.6:
                # Color adjustments for artistic variation
                enhancer = ImageEnhance.Color(img)
                img = enhancer.enhance(random.uniform(0.8, 1.2))
            return img

        def augment_graphic_design(img: Image.Image) -> Image.Image:
            """Augment graphic design images (preserve design elements)"""
            if random.random() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() > 0.6:
                # Contrast adjustments for design clarity
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(random.uniform(0.9, 1.3))
            return img

        # Map categories to their augmentation functions
        augmenters = {
            "architecture": augment_architecture,
            "art": augment_art,
            "graphic-design": augment_graphic_design
        }

        # Process each training image
        new_items = []
        for item in dataset["train"]:
            try:
                with Image.open(item["path"]) as img:
                    for i in range(augment_count):
                        # Apply category-specific augmentation
                        augmented_img = augmenters[item["category"]](img.copy())

                        # Create new filename
                        base, ext = os.path.splitext(item["filename"])
                        new_filename = f"{base}_aug_{i}{ext}"
                        dest_path = os.path.join(
                            self.output_dir, "train", item["category"], new_filename
                        )

                        # Save augmented image
                        augmented_img.save(dest_path)

                        # Record new item
                        new_items.append({
                            **item,
                            "filename": new_filename,
                            "path": dest_path,
                            "caption": f"Augmented {item['caption'].lower()}",
                            "is_augmented": True
                        })

            except Exception as e:
                logger.error(f"Failed to augment {item['filename']}: {str(e)}")

        # Add augmented items to training set
        dataset["train"].extend(new_items)
        logger.info(f"Added {len(new_items)} augmented images to training set")

    def quality_filter(self, dataset: Dict) -> Dict:
        """Apply final quality checks to filtered dataset"""
        filtered = {split: [] for split in dataset}

        for split, items in dataset.items():
            for item in items:
                # Check caption quality
                if len(item.get("caption", "").split()) < 6:
                    self._reject_image(item["path"], item["filename"], "Caption too short")
                    continue

                # Final dimension check after processing
                with Image.open(item["path"]) as img:
                    if img.width < 250 or img.height < 250:
                        self._reject_image(item["path"], item["filename"], "Too small after processing")
                        continue

                filtered[split].append(item)

        logger.info(f"Quality filtering complete. Retained {sum(len(v) for v in filtered.values())} items.")
        return filtered

    def run_pipeline(self) -> Dict:
        """Run complete data processing pipeline"""
        logger.info("Starting data processing pipeline...")

        # Step 1: Preprocess and validate images
        valid_images = self.preprocess_and_validate()
        if not valid_images:
            logger.error("No valid images to process. Exiting.")
            return {}

        # Step 2: Generate category-specific captions
        images_with_captions = self.generate_captions(valid_images)

        # Step 3: Split into train/val/test with category balance
        split_data = self.split_dataset(images_with_captions)

        # Step 4: Apply category-specific augmentation
        self.augment_training_data(split_data)

        # Step 5: Final quality filtering
        final_dataset = self.quality_filter(split_data)

        logger.info("Data processing pipeline completed successfully!")
        return final_dataset


# Example usage
if __name__ == "__main__":
    # Configuration
    INPUT_DIR = "raw_data"  # Folder with your raw images
    OUTPUT_DIR = "datasets"  # Output folder

    # Initialize processor and run pipeline
    processor = CategoryDataProcessor(INPUT_DIR, OUTPUT_DIR)
    result = processor.run_pipeline()

    # Print category distribution summary
    if result:
        print("\nFinal Dataset Distribution:")
        for split in ["train", "val", "test"]:
            print(f"\n{split.capitalize()}:")
            counts = {cat: 0 for cat in processor.categories}
            for item in result[split]:
                counts[item["category"]] += 1
            for cat, count in counts.items():
                print(f"  {cat}: {count} images")
