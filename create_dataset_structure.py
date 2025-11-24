import os

# Define disaster types
disaster_types = ['earthquake', 'flood', 'fire', 'hurricane', 'cyclone', 'tornado']

# Create directory structure
for split in ['train', 'validation', 'test']:
    for disaster in disaster_types:
        dir_path = os.path.join('dataset', split, disaster)
        os.makedirs(dir_path, exist_ok=True)
        print(f'Created: {dir_path}')

print('\n📁 Dataset structure created!')
print('\n📋 Next steps:')
print('1. Add your disaster images to the appropriate folders')
print('2. Recommended split: 70% train, 20% validation, 10% test')
print('3. Each folder should contain 100+ images for good results')

# Check current structure
print('\n📊 Current structure:')
for split in ['train', 'validation', 'test']:
    split_path = os.path.join('dataset', split)
    if os.path.exists(split_path):
        classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f'{split}/{cls}: {len(images)} images')