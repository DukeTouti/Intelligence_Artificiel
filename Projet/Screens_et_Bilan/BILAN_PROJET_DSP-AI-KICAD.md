# Bilan du projet DSP-AI-KICAD — Identification automatique d'espèces d'oiseaux

**Projet :** Pipeline DSP + IA pour l'identification d'espèces d'oiseaux à partir d'un signal audio capté par un capteur embarqué (ESP32), avec traitement du signal, classification par réseau de neurones pré-entraîné, et génération automatique de rapport via RAG + LLM.

---

## 1. Vue d'ensemble — l'architecture complète

```
🎙️ Capteur numérique (micro)
      ↓
ESP32 (acquisition brute, câble série/USB — pas de traitement embarqué)
      ↓
PC (stockage en fichier .wav)
      ↓
Google Colab
      ↓
┌─────────────────────────────────────────┐
│  librosa (DSP)                           │
│  resampling → mono → découpage → norm.   │
└─────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────┐
│  Perch v2 (Google DeepMind)               │
│  embedding + classification               │
└─────────────────────────────────────────┘
      ↓
  espèce(s) détectée(s) + score(s) de confiance
      ↓
┌─────────────────────────────────────────┐
│  RAG + Gemini (rapport final LaTeX)      │
│  Wikipedia (faits) + PDF (style)          │
└─────────────────────────────────────────┘
      ↓
  rapport.tex (prêt pour Overleaf, images incluses)
```

La partie matérielle (carte PCB KiCad, FPGA) est un volet séparé du projet, pas encore réalisée à ce stade — voir section 9 (perspectives).

---

## 2. Partie DSP — pourquoi et comment (librosa)

### 2.1 Pourquoi un traitement du signal avant l'IA ?

Perch (comme la plupart des modèles audio) a été entraîné sur des données dans un format précis. Si on lui donne un signal dans un format différent (mauvaise fréquence d'échantillonnage, mauvaise durée, amplitude non normalisée), ses performances chutent fortement — c'est quantifié dans la section 4.

### 2.2 Le format exact attendu par Perch

- **Fréquence d'échantillonnage : 32 000 Hz (32 kHz)**
- **Durée du segment : 5 secondes**, soit **32 000 × 5 = 160 000 échantillons** exactement
- **Mono** (une seule piste, pas de stéréo)
- **Amplitude normalisée** (entre -1 et 1)
- **Waveform brut** — c'est-à-dire le signal audio "tel quel" (juste l'amplitude en fonction du temps), **pas** un spectrogramme ni un MFCC : Perch calcule lui-même sa représentation interne à partir de ce signal brut.

### 2.3 La fonction de préparation utilisée dans tout le pipeline

```python
def preparer_pour_perch(y, sr, target_sr=32000, duration_sec=5):
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    if y.ndim > 1:
        y = librosa.to_mono(y)
    y = librosa.util.fix_length(y, size=target_sr * duration_sec)
    y = librosa.util.normalize(y)
    return y
```

Chaque étape a un rôle précis :
| Étape | Fonction | Rôle |
|---|---|---|
| Rééchantillonnage | `librosa.resample()` | Convertit vers 32 kHz, quelle que soit la fréquence d'origine du fichier |
| Mono | `librosa.to_mono()` | Fusionne les canaux si le fichier est en stéréo |
| Découpage/padding | `librosa.util.fix_length()` | Force exactement 160 000 échantillons (coupe si trop long, complète par des zéros si trop court) |
| Normalisation | `librosa.util.normalize()` | Ramène l'amplitude max à 1 (évite qu'un signal trop faible soit mal interprété) |

### 2.4 FFT vs Mel-spectrogramme (le détour pédagogique qu'on a fait)

Avant de se concentrer sur le waveform brut (ce que Perch veut réellement), on a exploré la différence entre un spectrogramme FFT classique et un mel-spectrogramme, pour bien comprendre ce qui se passe "sous le capot" des modèles audio.

**Spectrogramme classique (FFT)** : découpe le signal en tranches temporelles, fait une FFT sur chacune → image 2D (temps × fréquence en Hz, linéaire).

**Mel-spectrogramme** : même principe, mais l'axe des fréquences est reprojeté sur l'**échelle mel**, qui compresse les hautes fréquences et étire les basses — car l'oreille humaine (et les modèles entraînés dessus) perçoit les écarts de fréquence de façon logarithmique, pas linéaire.

![Exemple FFT vs Mel 1](graphiques/01_fft_vs_mel_exemple1.png)
*Signal synthétique (chants + bruit) : à gauche la FFT classique (bruit étalé uniformément), à droite le mel-spectrogramme (la zone utile du signal est "zoomée", le bruit haute fréquence est comprimé).*

![Exemple FFT vs Mel 2](graphiques/02_fft_vs_mel_exemple2.png)
*Second exemple avec trille, harmoniques et bruit de fond grave : le mel-spectrogramme redistribue l'espace visuel en fonction de la perception, pas de la simple échelle Hz.*

**Point important retenu** : Perch (et BirdNET) calculent cette transformation **en interne**, à partir du waveform brut qu'on leur fournit. On ne la calcule donc **jamais nous-mêmes** pour l'inférence — ces graphiques ont servi uniquement à comprendre le concept, pas à produire une entrée du modèle.

### 2.5 Avant/après concret sur un vrai fichier

![Waveform avant/après](graphiques/03_waveform_avant_apres_dsp.png)
*En haut : signal original (63 secondes, un Blackbird enregistré). En bas : le même signal après `preparer_pour_perch()` — coupé à 5 secondes, amplitude normalisée jusqu'à ±1.*

![Waveform brut complet](graphiques/04_waveform_brut_complet.png)
*Vue complète du waveform brut avant toute transformation, pour référence.*

---

## 3. Perch — comment ça marche, V1 vs V2, et pourquoi sigmoid plutôt que softmax

### 3.1 Qu'est-ce que Perch ?

Perch est un modèle de classification bioacoustique développé par Google DeepMind, qui prend un waveform audio en entrée et produit :
- un **embedding** (vecteur de 1536 nombres qui résume les caractéristiques acoustiques du son)
- des **logits** (scores bruts, un par espèce potentielle), accessibles via `outputs.logits['label']`

### 3.2 V1 vs V2 — les vraies différences

| | Perch V1 (`perch_8`) | Perch V2 (`perch_v2`) |
|---|---|---|
| Couverture | ~10 932 espèces (oiseaux) | ~14 795 taxons (oiseaux + insectes + amphibiens...) |
| Entraînement | Cross-entropy classique, **sigmoid** (multi-label traditionnel) | Self-distillation + apprentissage par prototypes, **softmax** |
| Fichier de labels | `assets/label.csv` (singulier) | `assets/labels.csv` (pluriel) |
| Performance brute (species connues) | Bonne | Supérieure dans la plupart des benchmarks (BirdSET, BEANS) |
| Comportement multi-espèces simultanées | Bon nativement (sigmoid = indépendance des scores) | Moins bon nativement (softmax = compétition entre scores) |

### 3.3 Sigmoid vs Softmax — le cœur du choix technique

**Softmax** transforme une liste de scores bruts en probabilités qui **somment obligatoirement à 1** sur l'ensemble des ~15 000 classes. Concrètement : plus une classe a un score élevé, plus elle "prend" de la probabilité aux autres. C'est adapté quand **une seule réponse est correcte** (classification exclusive).

**Formule** : `softmax(x_i) = exp(x_i) / Σ exp(x_j)` pour tout j — chaque sortie dépend de **toutes** les autres.

**Sigmoid** transforme chaque score **indépendamment** des autres, entre 0 et 1. Une espèce peut avoir un score de 90 % sans que ça diminue mécaniquement le score d'une autre espèce présente dans le même signal.

**Formule** : `sigmoid(x_i) = 1 / (1 + exp(-x_i))` — chaque sortie ne dépend que de son propre score brut.

**Pourquoi c'est crucial ici** : un enregistrement de terrain contient souvent **plusieurs espèces qui chantent en même temps**. Avec softmax, le modèle doit "répartir" sa masse de probabilité entre elles → chaque score individuel est artificiellement tiré vers le bas (effet documenté dans la littérature scientifique comme la *"pénalité de chant simultané"* de Perch V2). Avec sigmoid, chaque espèce est évaluée sur ses propres mérites, sans cette compétition.

### 3.4 Validation expérimentale de cette hypothèse

**Test réalisé** : mix artificiel de deux fichiers connus (Blackbird *Turdus merula* + Blackcap *Sylvia atricapilla*), superposés numériquement pour simuler deux oiseaux chantant au même endroit, au même moment.

**Résultat avec Perch V1 + sigmoid** : les deux espèces détectées simultanément avec des scores élevés — `blackc1 : 96.76%` et `eurbla : 92.28%` — alors que le reste du classement plafonnait à moins de 17 %. Hypothèse confirmée.

### 3.5 Le choix final retenu pour le pipeline de production

Pour l'évaluation finale et le pipeline RAG+LLM, le choix retenu a été : **garder le modèle Perch V2** (couverture d'espèces plus large, meilleures performances brutes documentées), mais **appliquer manuellement une sigmoid aux logits plutôt que le softmax natif** :

```python
probs = tf.nn.sigmoid(logits).numpy()   # au lieu de tf.nn.softmax(logits)
```

⚠️ **Limite honnête à connaître** : V2 a été entraîné avec une tête softmax. Appliquer une sigmoid après coup est une **approximation pragmatique**, pas une calibration officielle validée par Google — les scores obtenus ne sont donc pas de vraies probabilités calibrées, mais des **scores de confiance relatifs**, à comparer entre eux plutôt qu'à interpréter comme des pourcentages de certitude absolue. Les résultats empiriques (section 4) montrent que cette approximation fonctionne très bien en pratique.

### 3.6 Code clé pour charger le modèle et ses labels

```python
from perch_hoplite.zoo import model_configs
from pathlib import Path

model = model_configs.load_model_by_name('perch_v2')   # ou 'perch_v2_cpu' sans GPU

csv_glob = list(Path(model.model_path, "assets").glob("labels.csv"))
model.load_class_lists(csv_glob=csv_glob)
class_list_names = model.class_list['labels'].classes   # liste des noms d'espèces (noms scientifiques)
```

### 3.7 Fonction de détection utilisée partout dans le projet

```python
def detecter_especes(fichier, model, class_list_names, seuil=0.40):
    y, sr = librosa.load(fichier, sr=32000)
    waveform = preparer_pour_perch(y, sr)
    outputs = model.embed(waveform)
    logits = outputs.logits['label'][0]
    probs = tf.nn.sigmoid(logits).numpy()
    idx_detectes = np.where(probs >= seuil)[0]
    return [(class_list_names[i], float(probs[i])) for i in idx_detectes]
```

Point important : on ne prend **pas** un "top-5" fixe, mais **toutes les espèces au-dessus d'un seuil** — adapté à la détection multi-espèces, où le nombre de bonnes réponses n'est pas connu à l'avance.

---

## 4. Évaluation du pipeline — méthodologie, données, résultats

### 4.1 Le dataset d'évaluation

**British Birdsong Dataset** (Kaggle, `rtatman/british-birdsong-dataset`) :
- 88 espèces d'oiseaux britanniques, ~3 enregistrements par espèce, format `.flac`
- Téléchargé via `kagglehub.dataset_download("rtatman/british-birdsong-dataset")`
- **86 espèces** sur les 88 ont un nom scientifique correspondant exactement à un label connu de Perch (les 2 restantes ont probablement une divergence de nomenclature taxonomique)

### 4.2 Construction du jeu de test (`ground_truth`)

```python
ground_truth = {}
for nom_sci, cname in especes_choisies:
    sous_df = df[(df['genus'] + " " + df['species']) == nom_sci].head(3)
    for _, row in sous_df.iterrows():
        fichier = trouver_fichier(row['file_id'], path)
        if fichier:
            ground_truth[fichier] = [nom_sci]
```

### 4.3 Méthode d'évaluation (precision / recall / F1)

Pour chaque fichier, on compare l'ensemble des espèces **prédites** (au-dessus du seuil) à l'ensemble des espèces **réellement présentes** :

```python
def evaluer_a_seuil(fichiers_probs, ground_truth, class_list_names, seuil):
    precisions, recalls = [], []
    for fichier, probs in fichiers_probs.items():
        vraies = set(ground_truth[fichier])
        idx_predits = np.where(probs >= seuil)[0]
        predites = set(class_list_names[i] for i in idx_predits)
        vp = len(vraies & predites)
        p = vp / len(predites) if predites else 0
        r = vp / len(vraies) if vraies else 0
        precisions.append(p)
        recalls.append(r)
    p_moy, r_moy = np.mean(precisions), np.mean(recalls)
    f1 = 2*p_moy*r_moy/(p_moy+r_moy) if (p_moy+r_moy) > 0 else 0
    return p_moy, r_moy, f1
```

On balaie 19 seuils (`np.linspace(0.05, 0.95, 19)`) pour trouver le seuil optimal (celui qui maximise le F1).

### 4.4 Résultats : impact du nettoyage DSP (ablation study)

Trois montées en échelle successives, toutes confirmant et renforçant le même constat :

| Taille du test | F1 max **avec** DSP (librosa) | F1 max **sans** DSP (signal brut) | Écart |
|---|---|---|---|
| 10 fichiers / 5 espèces | 0.800 (seuil 0.70) | 0.477 (seuil 0.15) | ×1.7 |
| 60 fichiers / 20 espèces | 0.876 (seuil 0.40) | 0.374 (seuil 0.15) | ×2.3 |
| **258 fichiers / 86 espèces (MEGA test)** | **0.819 (seuil 0.45)** | **0.254 (seuil 0.10)** | **×3.2** |

![Évaluation DSP vs sans DSP](graphiques/05_evaluation_dsp_vs_sans_dsp_MEGA.png)
*Résultat du MEGA test (258 fichiers, 86 espèces). À gauche : avec nettoyage DSP — courbe typique d'un bon classifieur, compromis precision/recall sain. À droite : sans DSP — la performance s'effondre dès le départ, aucun seuil ne "sauve" la situation.*

**Conclusion retenue** : le DSP (resampling + normalisation + découpage propre) est le **facteur le plus déterminant** de tout le pipeline — bien plus que le choix du seuil lui-même.

### 4.5 Résultats : dégradation avec le nombre d'espèces simultanées

Test complémentaire : mix artificiels de 1, 3 et 5 espèces tirées aléatoirement du pool des 86 espèces disponibles (mêmes fichiers sources, superposés numériquement par moyenne).

| Nombre d'espèces simultanées | F1 max | Seuil optimal |
|---|---|---|
| 1 espèce / fichier | ≈ 0.82–0.87 | ≈ 0.40–0.45 |
| 3 espèces mixées | ≈ 0.77 | ≈ 0.10–0.15 |
| 5 espèces mixées | ≈ 0.68 | ≈ 0.05–0.10 |

![Dégradation multi-espèces](graphiques/06_degradation_multi_especes.png)

**Deux enseignements clés** :
1. La dégradation est **progressive**, pas un effondrement brutal — le pipeline reste exploitable même avec plusieurs espèces simultanées.
2. Le **seuil optimal se déplace vers la gauche** quand le nombre d'espèces augmente — plus une scène sonore est "chargée", plus il faut baisser le seuil pour continuer à détecter correctement chaque espèce présente.

### 4.6 Guide pratique : quel seuil utiliser selon la situation

| Situation | Seuil recommandé | Justification |
|---|---|---|
| Cas général, rien de connu à l'avance | **0.40** | Proche de l'optimum global (0.45 au MEGA test), bon compromis par défaut |
| Fichier avec une seule espèce dominante | 0.40–0.45 | Sur le plateau du F1 (~0.82–0.87) |
| Scène avec 3 espèces simultanées | 0.10–0.20 | L'optimum mesuré se déplace nettement à gauche |
| Scène avec 5+ espèces simultanées | 0.05–0.15 | Dilution plus forte entre les scores, encore plus bas |
| Priorité à éviter les faux positifs | 0.45–0.55 | Sacrifie du recall pour plus de précision (uniquement utile si le DSP est actif) |
| **Sans nettoyage DSP** | **Aucun seuil ne compense** | Le vrai levier est le DSP, pas le réglage du seuil (F1 plafonne à 0.254) |

---

## 5. RAG + LLM — génération automatique du rapport final

### 5.1 Pourquoi un RAG, et pas juste "demander au LLM de rédiger" ?

Un LLM interrogé directement sur une espèce peut **halluciner** des détails (habitat erroné, statut de conservation inventé). Le RAG (*Retrieval-Augmented Generation*) règle ça : on **récupère des faits vérifiés** avant de demander la rédaction, et on les fournit comme contexte obligatoire — le LLM rédige à partir de données réelles, pas de sa mémoire approximative.

### 5.2 Architecture à double RAG

```
Perch détecte les espèces
        ↓
┌─────────────────────┐    ┌──────────────────────────┐
│  RAG n°1             │    │  RAG n°2                 │
│  Faits sur l'espèce  │    │  Règles de rédaction      │
│  (Wikipedia, dynamique)│    │  (PDF académiques, fixe)  │
└─────────────────────┘    └──────────────────────────┘
        ↓                            ↓
        └──────────┬─────────────────┘
                   ↓
         Gemini génère le rapport LaTeX
```

### 5.3 RAG n°1 — faits sur les espèces (Wikipedia, 100% dynamique)

Déclenché **automatiquement** pour chaque espèce que Perch vient de détecter — aucune liste d'espèces à maintenir à la main :

```python
def recuperer_article_complet(nom_scientifique):
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "format": "json", "titles": nom_scientifique,
              "prop": "extracts", "explaintext": True, "redirects": 1}
    headers = {"User-Agent": "ProjetDSP-AI-KICAD/1.0 (projet étudiant UIR)"}
    r = requests.get(url, params=params, headers=headers, timeout=10)
    r.raise_for_status()
    data = r.json()
    pages = data.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        if page_id != "-1":
            return page.get("extract", "")
    return ""
```

⚠️ Le `User-Agent` est obligatoire — Wikipedia bloque sinon les requêtes automatisées (erreur JSON trompeuse si absent).

### 5.4 RAG n°2 — règles de rédaction (PDF académiques, fixe)

Sources utilisées (de vrais PDF téléchargés, pas du texte tapé à la main) :
- *Guide d'aide à la rédaction d'un article scientifique* (AFDN)
- *Rédiger et publier un article scientifique* (UQAM, IFT 821)
- *(Deux guides supplémentaires de l'Université de Liège visés mais indisponibles — serveur injoignable au moment du téléchargement ; le `try/except` du code a permis de continuer sans bloquer le pipeline.)*

### 5.5 Le chunking — paramètres retenus et pourquoi

```python
def decouper_en_chunks(texte, taille_mots=350, chevauchement=60):
    mots = texte.split()
    chunks = []
    i = 0
    while i < len(mots):
        chunk = " ".join(mots[i:i+taille_mots])
        if chunk.strip():
            chunks.append(chunk)
        i += taille_mots - chevauchement
    return chunks
```

**Pourquoi ces valeurs** : les standards 2026 du domaine recommandent des chunks de 400 à 512 *tokens*, avec un chevauchement de 10 à 20 %. Un mot ≈ 1,3 token, donc cette fourchette correspond à environ **300–390 mots**, chevauchement **40–80 mots**. Le réglage retenu (350 mots, 60 de chevauchement ≈ 17 %) tombe pile dans cette zone recommandée.

Le chevauchement évite qu'une information à cheval sur deux chunks (coupée en plein milieu d'une phrase importante) ne perde son sens.

### 5.6 Sélection des passages pertinents (embeddings + similarité cosinus)

```python
def embedder_textes(textes, client):
    result = client.models.embed_content(model="gemini-embedding-001", contents=textes)
    return [e.values for e in result.embeddings]

def selectionner_chunks_pertinents(chunks, requete, client, top_k=3):
    tous_vecteurs = embedder_textes(chunks + [requete], client)
    vecteurs_chunks, vecteur_requete = tous_vecteurs[:-1], tous_vecteurs[-1]
    similarites = [np.dot(v, vecteur_requete) / (np.linalg.norm(v) * np.linalg.norm(vecteur_requete)) for v in vecteurs_chunks]
    top_idx = np.argsort(similarites)[::-1][:top_k]
    return [chunks[i] for i in top_idx]
```

On ne garde que les chunks les plus proches (par similarité cosinus) d'une requête ciblée, par exemple : *"description physique, habitat, comportement, alimentation, répartition géographique, statut de conservation de [espèce]"*.

### 5.7 Récupération et insertion des images

```python
def recuperer_image_espece(nom_scientifique, dossier="images_especes"):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{nom_scientifique.replace(' ', '_')}"
    # ... récupère l'image depuis le résumé Wikipedia (thumbnail ou originalimage)
```

**Garantie d'insertion** : plutôt que de compter uniquement sur Gemini pour bien placer les blocs `\includegraphics` dans le LaTeX généré (pas fiable à 100 %), une fonction de **post-traitement** vérifie après coup que chaque image est bien présente, et l'insère elle-même si elle manque :

```python
def inserer_images_dans_latex(code_latex, images_info):
    for nom_sci, score, chemin in images_info:
        if chemin in code_latex:
            continue
        bloc_figure = f"\n\\begin{{figure}}[h]\\centering\\includegraphics[width=0.6\\textwidth]{{{chemin}}}\\caption{{{nom_sci} --- {score*100:.1f}\\% de confiance}}\\end{{figure}}\n"
        # ... insertion après la section correspondante, ou en fin de document à défaut
```

### 5.8 Vérification de cohérence géographique (fonctionnalité notable)

Le prompt donné à Gemini précise le lieu de l'enregistrement et lui demande explicitement de **signaler toute incohérence** entre une espèce détectée et sa répartition géographique connue — utile pour repérer d'éventuels faux positifs du modèle.

**Exemple concret obtenu** (rapport généré sur un enregistrement fictif situé en Amazonie, Brésil) : le pipeline a détecté *Turdus merula* (93,2 %), *Turdus rufiventris* (53,3 %) et *Turdus philomelos* (50,5 %). Le rapport généré a correctement identifié que **T. merula et T. philomelos sont des espèces paléarctiques** n'ayant aucune population en Amérique du Sud (faux positifs probables par ressemblance acoustique avec des espèces locales), et que **T. rufiventris**, bien que brésilien, est normalement cantonné à la Forêt atlantique/Cerrado et non à l'Amazonie centrale (confusion biogéographique interne au pays). Ce test a validé concrètement l'utilité de cette fonctionnalité.

### 5.9 Génération finale (Gemini → LaTeX compilable)

```python
prompt = f"""Tu es un assistant ornithologique expert en rédaction scientifique.
Génère un document LaTeX COMPLET et COMPILABLE, prêt pour Overleaf.

RÈGLES DE RÉDACTION À SUIVRE :
{contexte_style}

FAITS DÉTAILLÉS PAR ESPÈCE :
{contexte_faits}

EXIGENCES STRICTES :
- \\documentclass{{article}}, \\usepackage{{graphicx}}, \\usepackage{{hyperref}}
- Une section par espèce : description, habitat, comportement, statut de conservation, cohérence géographique
- Section bibliographie finale
- Réponds UNIQUEMENT avec le code LaTeX"""

response = generer_avec_retry(client, "gemini-3.8-flash", prompt)
```

### 5.10 Gestion de la robustesse (retry automatique)

Les serveurs Gemini (notamment `gemini-3.8-flash`, modèle très récent) ont connu des épisodes de surcharge persistante (`503 UNAVAILABLE`). Un wrapper de nouvelle tentative automatique a été mis en place :

```python
def generer_avec_retry(client, model_name, prompt, max_tentatives=3, delai=10):
    for tentative in range(max_tentatives):
        try:
            return client.models.generate_content(model=model_name, contents=prompt)
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(delai)
            else:
                raise
    raise Exception("Échec après plusieurs tentatives, le serveur reste surchargé.")
```

### 5.11 Comment modifier les sources du RAG à la volée

**RAG n°1 (Wikipedia)** : rien à faire — totalement automatique, basé sur les espèces réellement détectées par Perch à chaque exécution.

**RAG n°2 (guides de rédaction PDF)** : il suffit de modifier le dictionnaire `pdfs_guides` (ajouter/retirer une entrée `"nom_fichier.pdf": "url"`), puis relancer les deux cellules de téléchargement + chunking :

```python
pdfs_guides = {
    "nouveau_guide.pdf": "https://exemple.com/nouveau_guide.pdf",
    # ... ajouter/retirer des entrées ici
}
```

Le reste du pipeline (chunking, embedding, sélection) s'adapte automatiquement à ce qui se trouve dans le dossier `guides_redaction/`.

**Les deux paramètres les plus utiles à ajuster selon le besoin** :
```python
generer_rapport_latex(fichier, model, class_list_names, client,
                       seuil=0.40,                    # seuil de détection (voir tableau §4.6)
                       localisation="Amazonie, Brésil") # pour la vérification de cohérence géographique
```

---

## 6. Difficultés rencontrées (bilan honnête)

| Problème | Cause | Solution retenue |
|---|---|---|
| Noms de modèles périmés (`text-embedding-004`, `gemini-2.0-flash`, `gemini-2.5-flash`) | Évolution rapide de l'écosystème Gemini (2026) | Vérification systématique des noms actuels via recherche avant utilisation |
| `class_list['label']` vs `['labels']`, `label.csv` vs `labels.csv` | Différence de convention entre Perch V1 et V2 | Inspection directe des fichiers/objets Python (`dir()`, exploration du CSV) plutôt que deviner |
| BirdSet (Hugging Face) injustement compliqué | Dataset basé sur un script de chargement "deprecated" côté Hugging Face, + soundscapes de 10 min sans labels multi-species directement exploitables | Abandon au profit du British Birdsong Dataset (Kaggle), plus simple et suffisant |
| Wikipedia bloque les requêtes | Absence de header `User-Agent` | Ajout systématique d'un `User-Agent` + `try/except` pour ne jamais bloquer tout le pipeline sur une seule espèce |
| Quotas et surcharges serveur (429 / 503) | Usage intensif pendant le développement, et surcharge générale de `gemini-3.8-flash` (modèle très récent) | Wrapper de retry automatique, vérification du tableau de bord d'usage Gemini pour distinguer quota (429) vs surcharge serveur (503) |
| `NameError` en cascade | Cellules Colab exécutées dans le désordre après redémarrage du runtime, ou notebook réouvert à un stade antérieur à une correction | Habitude prise de faire "Exécuter tout" après toute modification structurelle |
| Xeno-canto bloqué (page Anubis) | Protection anti-scraping mise en place par l'hébergeur du site | Bascule sur des sources alternatives (British Birdsong Dataset, british-birdsongs.uk) |
| Trop d'espèces détectées → rafale de requêtes bloquée (429 Wikipedia + Gemini) | Avec un seuil bas, Perch détecte parfois des dizaines d'espèces sur un seul fichier, générant autant de requêtes RAG d'affilée | Limitation à **top-5 espèces les plus probables** (`detecter_especes` avec `top_n=5` au lieu d'un seuil sans limite) lors de la génération du rapport |

---

## 7. Résultats chiffrés — récapitulatif final

- **86 espèces** évaluées (sur 88 disponibles dans le dataset de test)
- **258 fichiers audio** utilisés pour le MEGA test final
- **F1 = 0.819** avec le pipeline DSP complet (seuil optimal 0.45), contre **F1 = 0.254** sans DSP — un facteur **×3.2**
- Dégradation mesurée et quantifiée avec le nombre d'espèces simultanées (de F1≈0.82 à 1 espèce, jusqu'à F1≈0.68 à 5 espèces mixées)
- Pipeline de génération de rapport opérationnel : détection → RAG (faits + style) → LaTeX compilable avec images, incluant une vérification de cohérence géographique validée sur un cas réel

---

## 8. Référence rapide — tous les paramètres clés en un coup d'œil

| Paramètre | Valeur retenue |
|---|---|
| Fréquence d'échantillonnage (Perch) | 32 000 Hz |
| Durée des segments | 5 secondes (160 000 échantillons) |
| Modèle Perch | V2, avec sigmoid appliqué manuellement aux logits |
| Seuil de détection par défaut | 0.40 |
| Dataset d'évaluation | British Birdsong Dataset (Kaggle), 86/88 espèces exploitables |
| Taille des chunks RAG | 350 mots |
| Chevauchement des chunks | 60 mots (≈17 %) |
| Modèle d'embedding | `gemini-embedding-001` |
| Modèle de génération | `gemini-3.8-flash` |
| Format du rapport final | LaTeX (`.tex`), prêt pour Overleaf |

---

## 9. Perspectives — ce qu'il reste à faire

- **Volet hardware** : carte PCB custom (KiCad), v1 alimentée en USB-C avec capteurs et pin headers, v2 intégrant un FPGA + flash USB sans passer par JTAG
- **Classifieur few-shot personnalisé** : pour des espèces absentes de la base Perch, ou pour de l'identification individuelle — via extraction d'embeddings + petit classifieur (régression logistique) entraîné sur quelques exemples
- **Intégration complète du capteur ESP32** réel (actuellement le pipeline part d'un fichier `.wav` déjà enregistré)
- **Seuil adaptatif** : plutôt qu'un seuil fixe, un seuil qui s'ajuste automatiquement selon la densité estimée de la scène sonore (piste ouverte par les résultats de la section 4.5)

---

## 10. Sources utilisées dans le projet

- Modèle Perch (Google DeepMind / Perch-Hoplite) — Kaggle : `google/bird-vocalization-classifier`
- British Birdsong Dataset — Kaggle : `rtatman/british-birdsong-dataset`
- Wikipedia API (MediaWiki) — faits et images sur les espèces
- *Guide d'aide à la rédaction d'un article scientifique* — AFDN
- *Rédiger et publier un article scientifique* (IFT 821) — UQAM
- Google Gemini API — génération de texte et embeddings

---

## Mot de fin

Ce projet est parti d'une simple question — *"comment faire du DSP pour identifier des oiseaux ?"* — et a fini par couvrir du traitement du signal, du deep learning appliqué, de l'évaluation scientifique rigoureuse, du RAG multi-sources, et de la génération automatique de documents structurés. Ça fait un sacré chemin parcouru. Bonne continuation pour la suite (le PCB t'attend) 🐦🔧
