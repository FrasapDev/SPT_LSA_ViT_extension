import subprocess
import sys

CORE = [
    # QUELLI SOPRA RUNNA FRA
    # 1. Risultato principale del paper (ViT contro SL-ViT) su tutti i dataset
    # ('ViT', 'CIFAR100'), ('SL-ViT', 'CIFAR100'),
    # ('ViT', 'CIFAR10'), 
    ('SL-ViT', 'CIFAR10'),
    ('ViT', 'SVHN'), ('SL-ViT', 'SVHN'),
    ('ViT', 'T-IMNET'), ('SL-ViT', 'T-IMNET'),
    # 2. Tabella 5: SPT e LSA separati
    ('S-ViT', 'CIFAR100'), ('L-ViT', 'CIFAR100'),

    # QUELLI SOTTO RUNNA CHITTO
    # # 3. SPT + LSA su un'architettura gerarchica
    # ('Swin', 'CIFAR100'), ('SL-Swin w/ Spool', 'CIFAR100'),
    # # 4. Tabella 4: le due componenti di LSA (temperatura e maschera diagonale)
    # ('T-ViT', 'CIFAR100'), ('M-ViT', 'CIFAR100'),
    # # 5. Confronto con una CNN
    # ('ResNet56', 'CIFAR100'),
    # # 6. Aggiunta confronto
    # ('SPT + T-ViT', 'CIFAR100'), ('SPT + M-ViT', 'CIFAR100'),
]

# Nome del modello -> opzioni da passare a main.py
MODELS = {
    'ViT':              ['--model', 'vit'],
    'S-ViT':            ['--model', 'vit', '--is_SPT'],
    'L-ViT':            ['--model', 'vit', '--is_LSA'],
    'SL-ViT':           ['--model', 'vit', '--is_SPT', '--is_LSA'],
    'T-ViT':            ['--model', 'vit', '--is_T'],
    'M-ViT':            ['--model', 'vit', '--is_M'],
    'SPT + T-ViT':      ['--model', 'vit', '--is_SPT', '--is_T'],
    'SPT + M-ViT':      ['--model', 'vit', '--is_SPT', '--is_M'],
    'Swin':             ['--model', 'swin'],
    'SL-Swin w/ Spool': ['--model', 'swin', '--is_SPT', '--is_LSA'],
    'ResNet56':         ['--model', 'resnet56'],
}

if __name__ == '__main__':
    for model, dataset in CORE:
        print(f'\n===== {model} su {dataset} =====')
        command = [sys.executable, 'main.py', '--dataset', dataset] + MODELS[model]
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f'ERRORE: {model} su {dataset} non completato')