import os
import urllib.request
import zipfile

URL = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
ZIP_PATH = 'dataset/tiny-imagenet-200.zip'
EXTRACTED = 'dataset/tiny-imagenet-200'   # nome della cartella dentro lo zip
FINAL = 'dataset/tiny_imagenet'           # nome che si aspetta utils/dataloader.py

if os.path.exists(FINAL):
    raise SystemExit(f'{FINAL} esiste già, non faccio nulla')

# 1. Scarica ed estrae
os.makedirs('dataset', exist_ok=True)
print('Scarico il dataset...')
urllib.request.urlretrieve(URL, ZIP_PATH)

print('Estraggo le immagini...')
with zipfile.ZipFile(ZIP_PATH) as z:
    z.extractall('dataset')

# 2. Sposta ogni immagine di val nella cartella della sua classe
print('Riordino val...')
val = f'{EXTRACTED}/val'
with open(f'{val}/val_annotations.txt') as f:
    for line in f:
        image, class_name = line.split('\t')[:2]   # es. val_0.JPEG  n03444034
        os.makedirs(f'{val}/{class_name}', exist_ok=True)
        os.replace(f'{val}/images/{image}', f'{val}/{class_name}/{image}')

os.rmdir(f'{val}/images')   # ora è vuota: se restasse, verrebbe letta come una classe

# 3. Nome finale e pulizia
os.rename(EXTRACTED, FINAL)
os.remove(ZIP_PATH)

print('Classi train:', len(os.listdir(f'{FINAL}/train')))   # atteso: 200
print('Classi val:  ', len([d for d in os.listdir(f'{FINAL}/val') if os.path.isdir(f'{FINAL}/val/{d}')]))   # atteso: 200
