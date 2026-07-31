# Fichiers audio de démonstration

Générez les 3 échantillons (un par classe de sentiment) avec :

```bash
python scripts/generate_samples.py
```

Cela produit :

- `positif.mp3` — un client satisfait qui remercie le service ;
- `negatif.mp3` — un client mécontent qui demande un remboursement ;
- `neutre.mp3` — une simple demande d'information sur les horaires.

Les fichiers sont ignorés par git (voir `.gitignore` du répertoire parent) pour
garder le dépôt léger — regénérez-les si besoin.
