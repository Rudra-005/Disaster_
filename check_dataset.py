import os

def check_dataset():
    print("Dataset structure check:")
    print("=" * 30)
    
    for split in ['train', 'validation', 'test']:
        split_path = os.path.join('dataset', split)
        if not os.path.exists(split_path):
            print(f'ERROR: {split_path} does not exist')
            continue
        
        classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        if not classes:
            print(f'ERROR: No class folders found in {split_path}')
            continue
        
        print(f"\n{split.upper()} SET:")
        total_images = 0
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f'  {cls}: {len(images)} images')
            total_images += len(images)
        print(f'  Total: {total_images} images')
    
    print("\nTo proceed with training:")
    print("1. Add disaster images to each folder")
    print("2. Minimum 50 images per class recommended")
    print("3. Then run cell 6 in the notebook")

if __name__ == "__main__":
    check_dataset()