"""
CNN Lane Detection - Détection de lignes de route
Utilise les fichiers .p (pickle) existants
Pour Windows + VS Code
"""

import numpy as np
import cv2
import pickle
import os
import traceback
from tensorflow import keras # type: ignore
from keras import layers
import matplotlib.pyplot as plt


# ==================== CONFIGURATION ====================
DATABASE_FILE = 'full_CNN_labels.p'
TRAIN_FILE = 'full_CNN_train.p'
VIDEO_INPUT = 'Lane detect test data.mp4'
VIDEO_OUTPUT = 'output_video_lanes1.mp4'
MODEL_PATH = 'detection_model.h5'

IMG_HEIGHT = 80
IMG_WIDTH = 160
BATCH_SIZE = 32
EPOCHS = 30


# ==================== SPLIT TRAIN/VAL ====================
def split_train_val(X, y, test_size=0.2, random_state=42):
    """Remplace sklearn train_test_split"""
    n = len(X)
    n_val = max(1, int(n * test_size))
    rng = np.random.default_rng(random_state)
    idx = np.arange(n)
    rng.shuffle(idx)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


# ==================== CHARGEMENT DES DONNÉES ====================
def load_pickle_data():
    print("\n" + "="*70)
    print(" CHARGEMENT DES DONNÉES")
    print("="*70)

    database = None
    train_data = None

    if os.path.exists(DATABASE_FILE):
        print(f"\n Chargement de {DATABASE_FILE}...")
        try:
            with open(DATABASE_FILE, 'rb') as f:
                database = pickle.load(f, encoding='latin1')
            print(f" {DATABASE_FILE} chargé avec succès")
            analyze_data_structure(database, DATABASE_FILE)
        except Exception as e:
            print(f" Erreur: {e}")
    else:
        print(f"\n Fichier introuvable: {DATABASE_FILE}")
        print(f"   Dossier actuel: {os.getcwd()}")

    if os.path.exists(TRAIN_FILE):
        print(f"\n Chargement de {TRAIN_FILE}...")
        try:
            with open(TRAIN_FILE, 'rb') as f:
                train_data = pickle.load(f, encoding='latin1')
            print(f" {TRAIN_FILE} chargé avec succès")
            analyze_data_structure(train_data, TRAIN_FILE)
        except Exception as e:
            print(f" Erreur: {e}")
    else:
        print(f"\n Fichier introuvable: {TRAIN_FILE}")
        print(f"   Dossier actuel: {os.getcwd()}")

    return database, train_data


def analyze_data_structure(data, name="Données"):
    print(f"    Analyse de {name}:")
    print(f"      Type: {type(data)}")

    if isinstance(data, np.ndarray):
        print(f"      Shape: {data.shape}")
        print(f"      Dtype: {data.dtype}")
        print(f"      Min: {data.min():.4f}, Max: {data.max():.4f}")

    elif isinstance(data, dict):
        print(f"      Clés: {list(data.keys())}")
        for key in data.keys():
            if isinstance(data[key], np.ndarray):
                print(f"      - '{key}': shape={data[key].shape}, dtype={data[key].dtype}")
            else:
                print(f"      - '{key}': type={type(data[key])}")

    elif isinstance(data, (list, tuple)):
        print(f"      Longueur: {len(data)}")
        if len(data) > 0:
            print(f"      Premier élément type: {type(data[0])}")
            if isinstance(data[0], np.ndarray):
                print(f"      Premier élément shape: {data[0].shape}")


# ==================== PRÉPARATION DES DONNÉES ====================
def prepare_data_correct(database, train_data):
    """
    Prépare et normalise les données pour l'entraînement
    database  = masques (labels)
    train_data = images RGB
    """
    print("\n" + "="*70)
    print(" PRÉPARATION DES DONNÉES")
    print("="*70)

    try:
        print(f"\n Structure de vos données:")
        print(f"   Database (labels): {len(database)} masques de shape {database[0].shape}")
        print(f"   Train (images):    {len(train_data)} images de shape {train_data[0].shape}")

        X = np.array(train_data).astype(np.float32) / 255.0
        y = np.array(database).astype(np.float32)  / 255.0

        print(f"\n Dimensions après conversion:")
        print(f"   X (images):  {X.shape}, range [{X.min():.3f}, {X.max():.3f}]")
        print(f"   y (masques): {y.shape}, range [{y.min():.3f}, {y.max():.3f}]")

        return X, y

    except Exception as e:
        print(f"\n Erreur préparation données: {e}")
        traceback.print_exc()
        return None, None


# ==================== MODÈLE CNN ====================
def build_cnn_model(input_shape=(80, 160, 3)):
    print("\n" + "="*70)
    print("  CONSTRUCTION DU MODÈLE CNN")
    print("="*70)
    print(f"\n Input shape: {input_shape}")

    inputs = layers.Input(shape=input_shape)

    # ENCODER
    conv1 = layers.Conv2D(32, (3,3), activation='relu', padding='same', name='conv1_1')(inputs)
    conv1 = layers.Conv2D(32, (3,3), activation='relu', padding='same', name='conv1_2')(conv1)
    pool1 = layers.MaxPooling2D((2,2), name='pool1')(conv1)
    drop1 = layers.Dropout(0.25, name='drop1')(pool1)
    print("   Block 1: 32 filtres, MaxPooling 2x2")

    conv2 = layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv2_1')(drop1)
    conv2 = layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv2_2')(conv2)
    pool2 = layers.MaxPooling2D((2,2), name='pool2')(conv2)
    drop2 = layers.Dropout(0.25, name='drop2')(pool2)
    print("   Block 2: 64 filtres, MaxPooling 2x2")

    # BOTTLENECK
    conv3 = layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv3_1')(drop2)
    conv3 = layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv3_2')(conv3)
    drop3 = layers.Dropout(0.3, name='drop3')(conv3)
    print("   Block 3: 128 filtres (Bottleneck)")

    # DECODER
    up1 = layers.UpSampling2D((2,2), name='up1')(drop3)
    concat1 = layers.concatenate([up1, conv2], name='concat1')
    conv4 = layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv4_1')(concat1)
    conv4 = layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv4_2')(conv4)
    drop4 = layers.Dropout(0.25, name='drop4')(conv4)
    print("   Block 4: 64 filtres, UpSampling 2x2, Skip connection")

    up2 = layers.UpSampling2D((2,2), name='up2')(drop4)
    concat2 = layers.concatenate([up2, conv1], name='concat2')
    conv5 = layers.Conv2D(32, (3,3), activation='relu', padding='same', name='conv5_1')(concat2)
    conv5 = layers.Conv2D(32, (3,3), activation='relu', padding='same', name='conv5_2')(conv5)
    print("   Block 5: 32 filtres, UpSampling 2x2, Skip connection")

    outputs = layers.Conv2D(1, (1,1), activation='sigmoid', padding='same', name='output')(conv5)
    print("\n Sortie: 1 canal, activation sigmoid")

    model = keras.Model(inputs=inputs, outputs=outputs, name='LaneDetectionCNN')
    return model


# ==================== ENTRAÎNEMENT ====================
def train_model():
    print("\n" + "="*70)
    print(" ENTRAÎNEMENT DU CNN")
    print("="*70)

    # 1. Charger les données
    database, train_data = load_pickle_data()

    if database is None or train_data is None:
        print("\n Données manquantes, arrêt.")
        return None

    # 2. Préparer les données via prepare_data_correct()
    X, y = prepare_data_correct(database, train_data)

    if X is None or y is None:
        print("\n Préparation échouée, arrêt.")
        return None

    # 3. Split train/validation
    X_train, X_val, y_train, y_val = split_train_val(X, y, test_size=0.2, random_state=42)

    print(f"\n Répartition des données:")
    print(f"   Entraînement: {X_train.shape[0]} échantillons")
    print(f"   Validation:   {X_val.shape[0]} échantillons")

    # 4. Construire le modèle
    model = build_cnn_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # 5. Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor='val_loss',
            save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5,
            restore_best_weights=True, verbose=1
        )
    ]

    # 6. Entraînement
    print("\n" + "="*70)
    print(" DÉMARRAGE DE L'ENTRAÎNEMENT")
    print("="*70)

    try:
        history = model.fit(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )

        with open('training_history.pkl', 'wb') as f:
            pickle.dump(history.history, f)

        plot_history(history)
        visualize_predictions(model, X_val, y_val)

        print(f"\n Modèle sauvegardé: {MODEL_PATH}")
        return model

    except Exception as e:
        print(f"\n Erreur entraînement: {e}")
        traceback.print_exc()
        return None


# ==================== VISUALISATION ====================
def plot_history(history):
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0,0].plot(history.history['loss'],     label='Train Loss', color='#3498db')
    axes[0,0].plot(history.history['val_loss'], label='Val Loss',   color='#e74c3c')
    axes[0,0].set_title('Loss'); axes[0,0].legend(); axes[0,0].grid(True)

    axes[0,1].plot(history.history['accuracy'],     label='Train Acc', color='#3498db')
    axes[0,1].plot(history.history['val_accuracy'], label='Val Acc',   color='#e74c3c')
    axes[0,1].set_title('Accuracy'); axes[0,1].legend(); axes[0,1].grid(True)

    if 'mean_io_u' in history.history:
        axes[1,0].plot(history.history['mean_io_u'],     label='Train IoU', color='#3498db')
        axes[1,0].plot(history.history['val_mean_io_u'], label='Val IoU',   color='#e74c3c')
        axes[1,0].set_title('IoU'); axes[1,0].legend(); axes[1,0].grid(True)

    if 'lr' in history.history:
        axes[1,1].plot(history.history['lr'], color='#9b59b6')
        axes[1,1].set_title('Learning Rate')
        axes[1,1].set_yscale('log'); axes[1,1].grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print(" Graphiques sauvegardés: training_history.png")
    plt.close()


def visualize_predictions(model, X_val, y_val, num_samples=5):
    if len(X_val) == 0:
        return

    indices = np.random.choice(len(X_val), min(num_samples, len(X_val)), replace=False)
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, num_samples * 3))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i, idx in enumerate(indices):
        img       = X_val[idx]
        true_mask = y_val[idx].squeeze()
        pred      = model.predict(np.expand_dims(img, 0), verbose=0)[0].squeeze()
        pred_bin  = (pred > 0.5).astype(np.float32)

        axes[i,0].imshow(img);       axes[i,0].set_title('Original');   axes[i,0].axis('off')
        axes[i,1].imshow(true_mask, cmap='gray'); axes[i,1].set_title('Vérité');     axes[i,1].axis('off')
        axes[i,2].imshow(pred,      cmap='gray'); axes[i,2].set_title('Prédiction'); axes[i,2].axis('off')
        axes[i,3].imshow(pred_bin,  cmap='gray'); axes[i,3].set_title('Binaire');    axes[i,3].axis('off')

    plt.tight_layout()
    plt.savefig('predictions_samples.png', dpi=150, bbox_inches='tight')
    print(" Prédictions sauvegardées: predictions_samples.png")
    plt.close()


# ==================== TRAITEMENT VIDÉO ====================
class LaneDetector:
    def __init__(self, model_path=MODEL_PATH):
        print(f"\n Chargement du modèle: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle {model_path} non trouvé")
        self.model = keras.models.load_model(model_path)
        self.recent_predictions = []
        self.smoothing_window   = 5
        print(" Modèle chargé avec succès")

    def process_frame(self, frame):
        h, w        = frame.shape[:2]
        small_frame = cv2.resize(frame, (IMG_WIDTH, IMG_HEIGHT))
        small_frame = small_frame.astype(np.float32) / 255.0

        if self.model.input_shape[-1] == 1 and small_frame.shape[-1] == 3:
            small_frame = cv2.cvtColor(small_frame, cv2.COLOR_RGB2GRAY)
            small_frame = np.expand_dims(small_frame, axis=-1)

        prediction = self.model.predict(np.expand_dims(small_frame, 0), verbose=0)[0]
        pred_mask  = (prediction.squeeze() * 255).astype(np.uint8)

        self.recent_predictions.append(pred_mask)
        if len(self.recent_predictions) > self.smoothing_window:
            self.recent_predictions.pop(0)

        smoothed_mask = np.mean(self.recent_predictions, axis=0).astype(np.uint8)
        full_mask     = cv2.resize(smoothed_mask, (w, h))

        overlay          = np.zeros_like(frame)
        overlay[:,:,1]   = full_mask
        return cv2.addWeighted(frame, 0.7, overlay, 0.8, 0)


def process_video(video_path=VIDEO_INPUT, output_path=VIDEO_OUTPUT):
    print("\n" + "="*70)
    print(" TRAITEMENT VIDÉO")
    print("="*70)

    if not os.path.exists(video_path):
        print(f"\n Vidéo introuvable: {video_path}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"\n Modèle introuvable: {MODEL_PATH}")
        return

    detector = LaneDetector()
    cap      = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"\n Impossible d'ouvrir: {video_path}")
        return

    fps          = int(cap.get(cv2.CAP_PROP_FPS))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n {width}x{height} | {fps} FPS | {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processed = detector.process_frame(frame_rgb)
            out.write(cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
            frame_count += 1
            if frame_count % 30 == 0:
                pct = (frame_count / total_frames) * 100
                print(f"\r   {pct:.1f}% ({frame_count}/{total_frames})", end='', flush=True)
    except KeyboardInterrupt:
        print("\n Interrompu")
    except Exception as e:
        print(f"\n Erreur: {e}")
        traceback.print_exc()
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    print(f"\n\n Vidéo sauvegardée: {os.path.abspath(output_path)}")


# ==================== MENU PRINCIPAL ====================
def main():
    print("\n" + "="*70)
    print("  CNN - DÉTECTION DE LIGNES DE ROUTE")
    print("="*70)
    print(f"\n Dossier: {os.getcwd()}")

    files_status = {
        DATABASE_FILE: os.path.exists(DATABASE_FILE),
        TRAIN_FILE:    os.path.exists(TRAIN_FILE),
        VIDEO_INPUT:   os.path.exists(VIDEO_INPUT),
        MODEL_PATH:    os.path.exists(MODEL_PATH)
    }

    print("\n Fichiers:")
    for file, exists in files_status.items():
        print(f"   {'✔' if exists else '✘'} {file}")

    while True:
        print("\n" + "="*70)
        print("OPTIONS:")
        print("1. Entraîner le modèle")
        print("2. Traiter une vidéo")
        print("3. Entraîner puis traiter")
        print("4. Afficher résultats")
        print("5. Explorer les données")
        print("6. Quitter")

        choice = input("\n Votre choix (1-6): ").strip()

        if choice == "1":
            if not files_status[DATABASE_FILE]:
                print(f"\n Données manquantes: {DATABASE_FILE}")
            else:
                train_model()
                files_status[MODEL_PATH] = os.path.exists(MODEL_PATH)

        elif choice == "2":
            if not files_status[MODEL_PATH]:
                print("\n Modèle introuvable, entraînez d'abord (option 1)")
            elif not files_status[VIDEO_INPUT]:
                print(f"\n Vidéo introuvable: {VIDEO_INPUT}")
            else:
                process_video()

        elif choice == "3":
            if not files_status[DATABASE_FILE]:
                print(f"\n Données manquantes: {DATABASE_FILE}")
            else:
                model = train_model()
                if model and files_status[VIDEO_INPUT]:
                    input("\n Appuyez sur Entrée pour traiter la vidéo...")
                    process_video()

        elif choice == "4":
            if os.path.exists('training_history.png'):
                os.startfile('training_history.png')
            else:
                print("\n Aucun historique trouvé")

        elif choice == "5":
            if files_status[DATABASE_FILE]:
                try:
                    with open(DATABASE_FILE, 'rb') as f:
                        data = pickle.load(f, encoding='latin1')
                    analyze_data_structure(data, DATABASE_FILE)
                except Exception as e:
                    print(f" Erreur: {e}")

        elif choice == "6":
            print("\n Au revoir!\n")
            break
        else:
            print("\n Choix invalide!")

        if choice != "6":
            input("\n Appuyez sur Entrée pour continuer...")


# ==================== EXÉCUTION ====================
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    try:
        main()
    except KeyboardInterrupt:
        print("\n Programme interrompu")
    except Exception as e:
        print(f"\n Erreur: {e}")
        traceback.print_exc()
