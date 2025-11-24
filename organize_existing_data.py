import os
import shutil
import random
from pathlib import Path

def organize_disaster_data():
    source_dir = r"C:\Users\rudra\OneDrive\Desktop\Disaster\disasters"
    
    # Mapping from source folders to target classes
    folder_mapping = {
        'earthquake': 'earthquake',
        'flood': 'flood', 
        'wildfire': 'fire',
        'cyclone': 'cyclone',
        'tsunami': 'hurricane',  # Using hurricane for tsunami
        'landslide': 'tornado',  # Using tornado for landslide
        'drought': 'earthquake',  # Adding drought to earthquake
        'biological and chemical pandemic': 'fire'  # Adding pandemic to fire
    }
    
    print("Organizing disaster dataset...")
    
    for source_folder, target_class in folder_mapping.items():
        source_path = os.path.join(source_dir, source_folder)
        
        if not os.path.exists(source_path):
            print(f"Skipping {source_folder} - folder not found")
            continue
            
        # Get all image files
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png']:
            image_files.extend(Path(source_path).glob(f'*{ext}'))
            image_files.extend(Path(source_path).glob(f'*{ext.upper()}'))
        
        if not image_files:
            print(f"No images found in {source_folder}")
            continue
            
        print(f"Found {len(image_files)} images in {source_folder}")
        
        # Shuffle for random split
        random.shuffle(image_files)
        
        # Split: 70% train, 20% validation, 10% test
        n_total = len(image_files)
        n_train = int(0.7 * n_total)
        n_val = int(0.2 * n_total)
        
        splits = {
            'train': image_files[:n_train],
            'validation': image_files[n_train:n_train + n_val],
            'test': image_files[n_train + n_val:]
        }
        
        # Copy files to target directories
        for split_name, files in splits.items():
            target_dir = f'dataset/{split_name}/{target_class}'
            os.makedirs(target_dir, exist_ok=True)
            
            for i, img_file in enumerate(files):
                # Create unique filename
                ext = img_file.suffix
                new_name = f'{target_class}_{source_folder}_{i:04d}{ext}'
                target_path = os.path.join(target_dir, new_name)
                
                shutil.copy2(img_file, target_path)
            
            print(f"  {split_name}: {len(files)} images -> {target_dir}")
    
    print("\nDataset organization complete!")
    
    # Show final counts
    print("\nFinal dataset structure:")
    for split in ['train', 'validation', 'test']:
        split_dir = f'dataset/{split}'
        if os.path.exists(split_dir):
            total = 0
            for class_dir in os.listdir(split_dir):
                class_path = os.path.join(split_dir, class_dir)
                if os.path.isdir(class_path):
                    count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    print(f"  {split}/{class_dir}: {count} images")
                    total += count
            print(f"  {split} total: {total} images")

if __name__ == "__main__":
    organize_disaster_data()