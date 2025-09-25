import os
from pathlib import Path
import shutil
import random
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def collect_dataset_files(source_dirs):
    """Collect all image and label files from source directories."""
    all_files = []
    class_files = []
    
    for source_dir in source_dirs:
        for root, _, files in os.walk(source_dir):
            root_path = Path(root)
            
            # Collect classes.txt files
            if 'classes.txt' in files:
                class_files.append(root_path / 'classes.txt')
            
            # Collect image and label pairs
            for file in files:
                if file.endswith('.bmp'):
                    img_path = root_path / file
                    txt_path = root_path / (img_path.stem + '.txt')
                    if txt_path.exists() and txt_path.name != 'classes.txt':
                        all_files.append((img_path, txt_path))
    
    return all_files, class_files

def unify_class_mappings(class_files):
    """Create a unified class mapping from all classes.txt files."""
    all_classes = set()
    for class_file in class_files:
        with open(class_file, 'r') as f:
            classes = [line.strip() for line in f.readlines()]
            all_classes.update(classes)
    
    # Create a sorted list of unique classes
    unified_classes = sorted(list(all_classes))
    return {cls: idx for idx, cls in enumerate(unified_classes)}, unified_classes

def update_label_file(src_label, dst_label, old_classes, class_mapping):
    """Update label file with new class indices."""
    with open(src_label, 'r') as f:
        lines = f.readlines()
    
    updated_lines = []
    for line in lines:
        parts = line.strip().split()
        if parts:
            old_idx = int(parts[0])
            old_class = old_classes[old_idx]
            new_idx = class_mapping[old_class]
            updated_lines.append(f"{new_idx} {' '.join(parts[1:])}\n")
    
    with open(dst_label, 'w') as f:
        f.writelines(updated_lines)

def create_yolo_dataset(source_dirs, output_dir, seed=42):
    """Create YOLO dataset with train/val/test split."""
    output_dir = Path(output_dir)
    random.seed(seed)
    np.random.seed(seed)
    
    # Create directory structure
    dirs = ['images/train', 'images/val', 'images/test',
            'labels/train', 'labels/val', 'labels/test']
    for d in dirs:
        (output_dir / d).mkdir(parents=True, exist_ok=True)
    
    # Collect all files
    print("Collecting files...")
    all_files, class_files = collect_dataset_files(source_dirs)
    random.shuffle(all_files)
    
    # Create unified class mapping
    print("Unifying class mappings...")
    old_class_lists = {}
    for class_file in class_files:
        with open(class_file, 'r') as f:
            old_class_lists[str(class_file)] = [line.strip() for line in f.readlines()]
    
    class_mapping, unified_classes = unify_class_mappings(class_files)
    
    # Save unified classes.txt
    with open(output_dir / 'classes.txt', 'w') as f:
        f.write('\n'.join(unified_classes))
    
    # Calculate splits
    total = len(all_files)
    train_size = int(0.7 * total)
    val_size = int(0.2 * total)
    
    splits = {
        'train': all_files[:train_size],
        'val': all_files[train_size:train_size + val_size],
        'test': all_files[train_size + val_size:]
    }
    
    # Process files
    class_counts = {'train': defaultdict(int),
                   'val': defaultdict(int),
                   'test': defaultdict(int)}
    
    print("\nProcessing files...")
    for split_name, files in splits.items():
        for idx, (img_path, label_path) in enumerate(files):
            # Determine which old class list to use based on the file's location
            for class_file_path, old_classes in old_class_lists.items():
                if str(img_path).startswith(str(Path(class_file_path).parent)):
                    break
            
            # Create new filenames
            new_name = f"{split_name}_{idx:06d}"
            new_img = output_dir / f"images/{split_name}" / f"{new_name}.bmp"
            new_label = output_dir / f"labels/{split_name}" / f"{new_name}.txt"
            
            # Copy and rename files
            shutil.copy2(img_path, new_img)
            
            # Update label file with new class indices and count classes
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        old_idx = int(parts[0])
                        old_class = old_classes[old_idx]
                        class_counts[split_name][old_class] += 1
            
            update_label_file(label_path, new_label, old_classes, class_mapping)
    
    return class_counts, unified_classes, splits

def plot_class_distribution(class_counts, unified_classes, output_dir):
    """Plot class distribution for each split."""
    splits = ['train', 'val', 'test']
    fig, axes = plt.subplots(len(splits), 1, figsize=(12, 5*len(splits)))
    
    for idx, split in enumerate(splits):
        counts = [class_counts[split][cls] for cls in unified_classes]
        axes[idx].bar(unified_classes, counts)
        axes[idx].set_title(f'Class Distribution - {split.capitalize()} Set')
        axes[idx].set_xlabel('Classes')
        axes[idx].set_ylabel('Count')
        axes[idx].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'class_distribution.png')
    plt.close()

def main():
    source_dirs = [
        r"D:\1ntelli\Shreyas_cleaned",
        r"D:\1ntelli\Saheen_cleaned",
        r"D:\1ntelli\Adhin_dataset"
    ]
    output_dir = Path(r"D:\1ntelli\combined_dataset")
    
    print("Creating YOLO dataset...")
    class_counts, unified_classes, splits = create_yolo_dataset(source_dirs, output_dir)
    
    # Print statistics
    print("\nDataset Statistics:")
    print("-" * 60)
    for split_name, files in splits.items():
        print(f"\n{split_name.capitalize()} set:")
        print(f"Total images: {len(files)}")
        print("\nClass distribution:")
        for cls in unified_classes:
            count = class_counts[split_name][cls]
            print(f"  {cls}: {count}")
    
    # Create visualization
    plot_class_distribution(class_counts, unified_classes, output_dir)
    print(f"\nClass distribution plot saved to {output_dir}/class_distribution.png")

if __name__ == "__main__":
    main()