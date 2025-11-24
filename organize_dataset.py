import os
import shutil
from pathlib import Path

def organize_images():
    """
    Organize images from a source directory into train/validation/test splits
    """
    
    # Ask user for source directory
    source_dir = input("Enter the path to your images directory: ").strip()
    
    if not os.path.exists(source_dir):
        print(f"Directory {source_dir} does not exist!")
        return
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(Path(source_dir).rglob(f'*{ext}'))
        all_images.extend(Path(source_dir).rglob(f'*{ext.upper()}'))
    
    print(f"Found {len(all_images)} images")
    
    if len(all_images) == 0:
        print("No images found!")
        return
    
    # Group images by disaster type (based on filename or folder)
    disaster_groups = {
        'earthquake': [],
        'flood': [],
        'fire': [],
        'hurricane': [],
        'cyclone': [],
        'tornado': []
    }
    
    # Categorize images based on filename keywords
    for img_path in all_images:
        filename = img_path.name.lower()
        folder_name = img_path.parent.name.lower()
        
        categorized = False
        for disaster in disaster_groups.keys():
            if disaster in filename or disaster in folder_name:
                disaster_groups[disaster].append(img_path)
                categorized = True
                break
        
        if not categorized:
            print(f"Could not categorize: {img_path}")
    
    # Show distribution
    print("\nImage distribution:")
    for disaster, images in disaster_groups.items():
        print(f"{disaster}: {len(images)} images")
    
    # Split and copy images
    for disaster, images in disaster_groups.items():
        if len(images) == 0:
            continue
            
        # Split: 70% train, 20% validation, 10% test
        n_train = int(0.7 * len(images))
        n_val = int(0.2 * len(images))
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        # Copy images to respective folders
        for split, split_images in [('train', train_images), ('validation', val_images), ('test', test_images)]:
            dest_dir = f'dataset/{split}/{disaster}'
            os.makedirs(dest_dir, exist_ok=True)
            
            for i, img_path in enumerate(split_images):
                dest_path = os.path.join(dest_dir, f'{disaster}_{i:04d}{img_path.suffix}')
                shutil.copy2(img_path, dest_path)
            
            print(f"Copied {len(split_images)} images to {dest_dir}")

if __name__ == "__main__":
    organize_images()
    print("\nDataset organization complete!")
    print("Now re-run cell 4 in the notebook to load the organized data.")