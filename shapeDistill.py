import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
# import tensorflow_probability as tfp
import tensorflow as tf
import segmentation_models as sm
import tensorflow as tf
tf.keras.backend.set_image_data_format('channels_last')
from PIL import Image
from tensorflow.keras import layers, models, losses, Input
# In[2]:
from sklearn.utils import shuffle
from pyefd import elliptic_fourier_descriptors,calculate_dc_coefficients,reconstruct_contour
import sys
import os
import glob
import random
import time
from tensorflow import keras
import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from sklearn.model_selection import train_test_split
from segmentation_models import Unet, Linknet, PSPNet, FPN
from tensorflow.python.keras.metrics import MeanMetricWrapper
from segmentation_models.utils import set_trainable
from torch.utils.data import Dataset
from tensorflow.keras.callbacks import ModelCheckpoint
import torch

# In[3]:


# python only_vae.py  -alpha 0.7 -beta 0.2 -teacher_model resnet50 -student_model resnet18 -gpu 4 -epochs 200 -n 2 -s_run 0 -t_run 0 -rerun 0 -dataset kvasir -order 60 -run_vae 0


import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-alpha", "--alpha", help='[0,1]', type=float, required=True)
parser.add_argument("-beta", "--beta", help='[0,1]', type=float, required=True)
parser.add_argument("-teacher_model", "--teacher_model", help='[resnet50,resnet18]', type=str, required=True)
parser.add_argument("-student_model", "--student_model", help='[resnet50,resnet18]', type=str, required=True)
parser.add_argument("-gpu", "--gpu", default='0', help='gpu number', type=str, required=True)
parser.add_argument("-epochs", "--epochs", type=int, required=True)
parser.add_argument("-n", "--seed", type=int, required=True)
parser.add_argument("-s_run", "--s_run", type=int, required=True)
parser.add_argument("-t_run", "--t_run", type=int, required=True)
parser.add_argument("-rerun", "--rerun", type=int, required=False)
parser.add_argument("-dataset", "--dataset", type=str, required=True)
parser.add_argument("-order", "--order", type=int, required=True)
parser.add_argument("-run_vae", "--run_vae", type=int, required=True)


args = parser.parse_args()

dataset=args.dataset

IMG_SIZE = 256
order = args.order
seeds = [0,101,200,40]
PATCH_SIZE = 256
GPU_NUMBER = args.gpu
num_epochs= args.epochs
os.environ['CUDA_VISIBLE_DEVICES']=GPU_NUMBER
batchsize=8
saving_checkpoint = False
save_checkpoint_every = 20
run_teacher_model= args.t_run
run_student_model= args.s_run
retrain= args.rerun
names_model='V1'
if names_model=='V1':
    conf='PRED& PRED'
elif names_model=='V2':
    conf='FEAT & FEAT'
else:
    conf= ' PRED & FEAT'

SAVE_PLOTS=True


print('Total epochs:', num_epochs)
print(f'Checkpoint Save every:{save_checkpoint_every} epochs')


# %%

main_folder=f'unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.student_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}'
folder_teacher = f'unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.teacher_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/teacher'    
folder_student1 = f'KD_unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.student_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/student1'   
print(f'Saving plots, trained_mode and losses to folder: {folder_teacher}, {folder_student1}')

checkpoint_folder_teacher = os.path.join(folder_teacher, 'checkpoints_teacher')
checkpoint_folder_student1 = os.path.join(folder_student1, 'checkpoints_student1')

print(f'Saving checkpoints: {checkpoint_folder_teacher}')
print(f'Saving checkpoints: {checkpoint_folder_student1}')


def check_folder(folder):
  if not os.path.exists(folder):
    os.makedirs(folder)
    


check_folder(folder_teacher)
check_folder(folder_student1)

if run_student_model==-1:
    loss_curves = f'classification_loss_curves_full_dataset_updated.jpg' 
else:
    loss_curves = f'classification_loss_curves_full_dataset.jpg'

print(f'Loss Curves Path: {loss_curves}')

vae_folder = f'shape_saved_models/{args.dataset}_saved_model'
check_folder(vae_folder)

# Adding A/B column for diagnosis
def positiv_negativ_diagnosis(mask_path):
    value = np.max(cv2.imread(mask_path))
    if value > 0 : return 1
    else: return 0


# df






def load_ben_color(path, sigmaX=10):
    image = cv2.imread(path)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        
    return image

if dataset == 'busi':
    print("*************************************************************************************")
    print("Dataset BUSI SELECTED")
    print("*************************************************************************************")
    data_dir='Datasets/Dataset_BUSI_with_GT/'
    train_df = pd.read_csv(data_dir+'train.csv')
    val_df = pd.read_csv(data_dir+'valid.csv')
    test_df = pd.read_csv(data_dir+'test.csv')
  

elif dataset == 'lggmri':
    
    print("*************************************************************************************")
    print("Dataset LGGMRI SELECTED")
    print("*************************************************************************************")
    # Path to all data
    DATA_PATH = "Datasets/lgg-mri-segmentation/"

    train_df = pd.read_csv(f'{DATA_PATH}/train_labels.csv')
    val_df = pd.read_csv(f'{DATA_PATH}/val_labels.csv')
    test_df = pd.read_csv(f'{DATA_PATH}/test_labels.csv')
    final_test_df = pd.read_csv(f'{DATA_PATH}/final_test_df.csv')
elif dataset=='kvasir':
    '''df=pd.read_csv('Datasets/hyper_kvasir_dataset/segmented-images/all_labels.csv')
    
    train_df, val_df = train_test_split(df, test_size=0.1 , random_state=42)
    # Split train_df into train_df and test_df
    train_df, test_df = train_test_split(train_df, test_size=0.15, random_state=42)'''
    train_df=pd.read_csv('Datasets/hyper_kvasir_dataset/segmented-images/train_labels.csv')
    val_df= pd.read_csv('Datasets/hyper_kvasir_dataset/segmented-images/valid_labels.csv')
    test_df= pd.read_csv('Datasets/hyper_kvasir_dataset/segmented-images/test_labels.csv')
    


elif dataset=='ham':
    print("*************************************************************************************")
    print("Dataset HAM10000 SELECTED")
    print("*************************************************************************************")
    data_dir='Datasets/ham1000-segmentation-and-classification/'
    df=pd.read_csv(data_dir+'all_ground_truth_with_masks.csv')
    train_df, val = train_test_split(df, test_size=0.25, stratify = df['label'], random_state=seeds[args.seed])
    val_df,test_df = train_test_split(val, test_size=0.7, stratify = val['label'], random_state=seeds[args.seed])

elif dataset=='mpeg':
    print("*************************************************************************************")
    print("Dataset HAM10000 SELECTED")
    print("*************************************************************************************")
    data_dir='Datasets/MPEG7dataset/'
    df=pd.read_csv(data_dir+'all_ground_truth_with_masks.csv')
    train_df, val = train_test_split(df, test_size=0.25, stratify = df['label'], random_state=seeds[args.seed])
    val_df,test_df = train_test_split(val, test_size=0.7, stratify = val['label'], random_state=seeds[args.seed])
elif dataset=='left_atrial':
    print("*************************************************************************************")
    print("Dataset Left atrial segmentation SELECTED")
    print("*************************************************************************************")
    data_dir='Datasets/left_atrial_segmentation/'
    df=pd.read_csv(data_dir+'all_labels.csv')
    train_df, val = train_test_split(df, test_size=0.25, random_state=seeds[args.seed])
    val_df,test_df = train_test_split(val, test_size=0.7, random_state=seeds[args.seed])
elif dataset=='ultrasound_nerve':
    print("*************************************************************************************")
    print("Dataset ultrasound nerve segmentation SELECTED")
    print("*************************************************************************************")
    data_dir='Datasets/ultrasound-nerve-segmentation/'
    train_df=pd.read_csv(data_dir+'train_labels.csv')
    val_df=pd.read_csv(data_dir+'val_labels.csv')
    test_df=pd.read_csv(data_dir+'test_labels.csv')




train_df = shuffle(train_df)
val_df=shuffle(val_df)
test_df=shuffle(test_df)
print(f"Length of train:{len(train_df)}, val:{len(val_df)}, test:{len(test_df)}")


# print(f'##############################{len(train_df)}###############################')

print("###############################################CSV LOADED#########################################")


def normalizing(img):
    norm = cv2.normalize(img, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return norm


def has_shape(mask, threshold=0.01):
        """
        Returns True if the mask has more than `threshold`% non-zero pixels.
        """
        return np.sum(mask) / np.prod(mask.shape) > threshold

    # Function to load the mask and apply has_shape
def is_nonempty_mask(mask_path, threshold=0.01):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return False
        mask = cv2.resize(mask, (256, 256))  # Optional: match VAE input shape
        return has_shape(mask, threshold)


 


import albumentations as A

transforms = A.Compose([
    A.Resize(width = PATCH_SIZE, height = PATCH_SIZE, p=1.0),
    A.HorizontalFlip(p=0.5),
    # A.VerticalFlip(p=0.5),
    # A.RandomRotate90(p=0.5),
    A.Transpose(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.01, scale_limit=0.04, rotate_limit=0, p=0.25),

    
    
    #A.Normalize(p=1.0),
])
val_transforms = A.Compose([
    A.Resize(width=PATCH_SIZE, height=PATCH_SIZE, p=1.0),
])

# In[18]:
class Dataloader(keras.utils.Sequence):
    """Load data from dataset and form batches

    Args:
        dataset: instance of Dataset class for image loading and preprocessing.
        batch_size: Integer number of images in batch.
        shuffle: Boolean, if `True` shuffle image indexes each epoch.
    """
    def __init__(self, dataset, batch_size=1, shuffle=False,mode='train'):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(dataset))
        self.mode=mode
        self.on_epoch_end()

    def __len__(self):
        """Denotes the number of batches per epoch"""
        return len(self.indexes) // self.batch_size

    def __getitem__(self, i):
        # Collect batch data
        start = i * self.batch_size
        stop = (i + 1) * self.batch_size
        batch_images = []
        batch_masks = []

        for j in self.indexes[start:stop]:
            image, mask = self.dataset[j]
            batch_images.append(image)
            batch_masks.append(mask)

        # Convert to NumPy arrays
        image_batch = np.stack(batch_images, axis=0)
        mask_batch = np.stack(batch_masks, axis=0)
        
        return (image_batch, mask_batch)

    def on_epoch_end(self):
        """Callback function to shuffle indexes each epoch"""
        if self.shuffle:
            self.indexes = np.random.permutation(self.indexes)


# In[19]:
class BrainMriDataset(Dataset):
    def __init__(self, df, transforms, preprocessing=None, vae_only=False):
        self.df = df
        self.transforms = transforms
        self.preprocessing = preprocessing
        self.vae_only = vae_only  # NEW FLAG

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Load image and mask
        image = load_ben_color(self.df.iloc[idx, 1])
        mask = cv2.imread(self.df.iloc[idx, 2], 0)  # grayscale
        mask = normalizing(mask)  # (H, W, 1) float32 in [0,1]

        # Preprocess image if needed (e.g., for Unet)
        if self.preprocessing:
            image = self.preprocessing(image)

        # Apply the SAME augmentation to both
        augmented = self.transforms(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

        # Return based on usage
        if self.vae_only:
            return mask, mask  # For VAE: input = target = mask
        else:
            return image, mask  # For U-Net: input = image, target = mask

BACKBONE = args.teacher_model
preprocess_input = sm.get_preprocessing(BACKBONE)
train_dataset = BrainMriDataset(df=train_df, transforms=transforms, preprocessing=preprocess_input)
train_dataloader = Dataloader(train_dataset, batch_size=batchsize, shuffle=True)


# val

val_dataset = BrainMriDataset(df=val_df, transforms=transforms, preprocessing=preprocess_input)
val_dataloader = Dataloader(val_dataset, batch_size=batchsize, shuffle=True)




#test
test_dataset = BrainMriDataset(df=test_df, transforms=val_transforms, preprocessing=preprocess_input)
# final_test_dataset = BrainMriDataset(df=final_test_df, transforms=val_transforms, preprocessing=preprocess_input)
test_dataloader = Dataloader(test_dataset, batch_size=1, shuffle=False)

# In[20]:

train_dataset_vae = BrainMriDataset(train_df, transforms, preprocessing=preprocess_input, vae_only=True)
train_dataloader_vae = Dataloader(train_dataset_vae, batch_size=batchsize, shuffle=True)
val_dataset_vae = BrainMriDataset(val_df, transforms, preprocessing=preprocess_input, vae_only=True)
val_dataloader_vae = Dataloader(val_dataset_vae, batch_size=batchsize, shuffle=True)
test_dataset_vae = BrainMriDataset(test_df, val_transforms, preprocessing=preprocess_input, vae_only=True)
test_dataloader_vae = Dataloader(test_dataset_vae, batch_size=batchsize, shuffle=False)



# helper function for data visualization
def visualize(**images):
    """PLot images in one row."""
    n = len(images)
    plt.figure(figsize=(16, 5))
    for i, (name, image) in enumerate(images.items()):
        plt.subplot(1, n, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.title(' '.join(name.split('_')).title())
        plt.imshow(image)
    plt.show()


def get_best_model(folder_name):
    files=os.listdir(folder_name)
    matching=[]
    hdf5_matching=[]
    flag=0
    for s in files:
      if 'index' in s:
        matching.append(s)
        flag=0
      elif '.hdf5' in s:
        hdf5_matching.append(s)
        flag=1
    #print(matching)
    if flag==0:
      final_matching = [s[:-6] for s in matching]
      # print(final_matching)
      split_matching = [int(s.split(':')[1]) for s in final_matching]
      # print("split matching", files)
      
      
      split_matching.sort()
      index=(split_matching[-1])
      final_file= [s for s in final_matching if str(index) in s]
      return final_file
    else:
      return hdf5_matching[-1]

def get_best_model1(folder_name):
    files=os.listdir(folder_name)
    matching = [s for s in files if 'index' in s]
    #print(matching)
    final_matching = [s[:-6] for s in matching]
    # print(final_matching)
    split_matching = [int(s.split(':')[1]) for s in final_matching]
    
    
    split_matching.sort()
    index=(split_matching[-1])
    final_file= [s for s in final_matching if str(index) in s]
    return final_file
#saved_model/V1_alpha_0.2_beta_0.2_run_1/student1

def delete_old_files(dir):
    for f in os.listdir(dir):
        os.remove(os.path.join(dir, f))




def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (256, 256))
    mask = mask.astype("float32") / 255.0
    return np.expand_dims(mask, axis=-1)  # shape: (256, 256, 1)

test_mask_paths = test_df["mask_path"].tolist()
test_masks = np.array([load_mask(p) for p in test_mask_paths])
print("Shape of masks array:", test_masks.shape)  # (N, 256, 256, 1)




# -----------------------------
# Sampling Layer for VAE
# -----------------------------
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon



def vae_loss_fn(original, reconstruction, z_mean, z_log_var, kl_weight=0.001):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(original, reconstruction))
    ssim = 1 - tf.reduce_mean(tf.image.ssim(original, reconstruction, max_val=1.0))
    kl = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    return bce + 0.5*ssim + 0.01*kl


# exit()




input_shape = (256, 256, 1)
latent_dim = 256
n_classes = 1
encoder_weights = None  # or None

# --- DECODER BLOCK: FiLM + Attention ---
def decoder_block_with_film_attention(x, z_pred, filters, name_prefix, upsample=True):
    if upsample:
        x = layers.UpSampling2D(name=f'{name_prefix}_upsample')(x)

    x = layers.Conv2D(filters, 3, padding='same', activation='relu',
                      name=f'{name_prefix}_conv1')(x)

    # FiLM modulation
    gamma = layers.Dense(filters, name=f'{name_prefix}_gamma')(z_pred)
    beta = layers.Dense(filters, name=f'{name_prefix}_beta')(z_pred)
    gamma = layers.Reshape((1, 1, filters), name=f'{name_prefix}_gamma_reshape')(gamma)
    beta = layers.Reshape((1, 1, filters), name=f'{name_prefix}_beta_reshape')(beta)
    x = layers.Add(name=f'{name_prefix}_film')([
        layers.Multiply()([x, gamma]), beta
    ])

    # Spatial attention from latent
    spatial_size = (x.shape[1], x.shape[2])
    attn_map = layers.Dense(spatial_size[0] * spatial_size[1], activation='sigmoid',
                            name=f'{name_prefix}_attn_dense')(z_pred)
    attn_map = layers.Reshape((spatial_size[0], spatial_size[1], 1),
                              name=f'{name_prefix}_attn_map')(attn_map)
    x = layers.Multiply(name=f'{name_prefix}_attn_modulate')([x, attn_map])
    return x

# --- BUILD MODEL ---
def build_encoder(backbone, input_shape=(256, 256, 1), latent_dim=256, n_classes=1):
    # Custom input layer
    inputs = Input(shape=input_shape, name='data')

    # Force connection between `inputs` and the U-Net model
    base_unet = sm.Unet(backbone, input_shape=input_shape,
                        classes=n_classes, activation=None, encoder_weights=None)

    base_output = base_unet(inputs)  # <<<<< Connect inputs here

    # Now extract a layer from the base model
    encoder_output = base_unet.get_layer('stage4_unit1_relu1').output  # or use functional way

    # Optional: You must access encoder_output in a way that traces back to `inputs`
    # Safer: Use functional-style intermediate model
    encoder_func = tf.keras.Model(base_unet.input, encoder_output)
    encoder_output_connected = encoder_func(inputs)

    # Latent vector
    z_avg = layers.GlobalAveragePooling2D(name='z_gap')(encoder_output_connected)
    z_mean = layers.Dense(latent_dim, name="z_mean")(z_avg)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(z_avg)
    z = Sampling()([z_mean, z_log_var])

    return models.Model(inputs, [z, z_mean, z_log_var, encoder_output_connected], name="encoder")


def build_decoder(latent_dim, encoder_feature_shape, n_classes=1):
    z_input = Input(shape=(latent_dim,))
    encoder_output_input = Input(shape=encoder_feature_shape)

    x = decoder_block_with_film_attention(encoder_output_input, z_input, filters=512, name_prefix='dec1')
    x = decoder_block_with_film_attention(x, z_input, filters=256, name_prefix='dec2')
    x = decoder_block_with_film_attention(x, z_input, filters=128, name_prefix='dec3')
    feature = decoder_block_with_film_attention(x, z_input, filters=64, name_prefix='dec4')

    final_output = layers.Conv2D(n_classes, 1, activation='sigmoid', name='seg_output')(feature)

    return models.Model(inputs=[z_input, encoder_output_input], outputs=[final_output,feature], name="decoder")


def build_vae_model(backbone, input_shape=(256, 256, 1), latent_dim=256, n_classes=1):
    encoder = build_encoder(backbone, input_shape=input_shape, latent_dim=latent_dim, n_classes=n_classes)
    dummy_input = tf.keras.Input(shape=input_shape)
    _, _, _, dummy_encoder_output = encoder(dummy_input)
    encoder_feature_shape = dummy_encoder_output.shape[1:]

    decoder = build_decoder(latent_dim=latent_dim, encoder_feature_shape=encoder_feature_shape, n_classes=n_classes)

    inputs = tf.keras.Input(shape=input_shape)
    z, z_mean, z_log_var, encoder_output = encoder(inputs)
    reconstructed,feature = decoder([z, encoder_output])

    vae = tf.keras.Model(inputs, [z,reconstructed], name="VAE")

    # Add custom loss
    reconstruction_loss = tf.keras.losses.binary_crossentropy(inputs, reconstructed)
    reconstruction_loss = tf.reduce_mean(reconstruction_loss)

    kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    vae.add_loss(reconstruction_loss + kl_loss)
    vae.add_metric(reconstruction_loss, name="recon_loss")
    vae.add_metric(kl_loss, name="kl_loss")
    return vae,encoder,decoder

latent_dim = 256  #32

vae, encoder,decoder= build_vae_model(backbone='resnet34', input_shape=(256, 256, 1), latent_dim=latent_dim, n_classes=1)

# 2. Compile model
vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4))

# 3. Train model


from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=40,
    restore_best_weights=True,
    verbose=1
)

# -----------------------------
# Train the VAE
# -----------------------------

import time

start_time = time.time()
if args.run_vae:
    vae.fit(train_dataloader_vae, validation_data=val_dataloader_vae, epochs=args.epochs, callbacks=[early_stop])
    
    vae.save_weights(f"{vae_folder}/resnet34_vae_mask_model.h5")
    # encoder.save_weights(f"{vae_folder}/resnet50_vae_encoder_model.h5")
    # decoder.save_weights(f"{vae_folder}/resnet50_vae_decoder_model.h5")
else:
   
    vae.load_weights(f"{vae_folder}/resnet34_vae_mask_model.h5")
    # encoder.load_weights(f"{vae_folder}/resnet50_vae_encoder_model.h5")
    # decoder.load_weights(f"{vae_folder}/resnet50_vae_decoder_model.h5")

end_time = time.time()
total_training_time = end_time - start_time


def get_shape_prior(test_masks):

    # Pick a few test masks to visualize
    num_examples = 20
    test_masks_sample = test_masks[:num_examples]

    # Get VAE predictions
    _,reconstructed_masks = vae.predict(test_masks_sample)
 
    # Plot original vs reconstructed
    for i in range(num_examples):
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))

        axs[0].imshow(test_masks_sample[i].squeeze(), cmap='gray')
        axs[0].set_title("Original")
        axs[0].axis('off')

        axs[1].imshow(reconstructed_masks[i].squeeze(), cmap='gray')
        axs[1].set_title("Reconstructed")
        axs[1].axis('off')

        plt.tight_layout()
        fig.savefig(f"{main_folder}/loaded_reconstruction_{i}.png")
        plt.close(fig)
# get_shape_prior(test_masks)


######################################################################################################################
#######################################################################################################################
#########################################################################################################################






class SaveBestUNetCallback(tf.keras.callbacks.Callback):
    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath
       
        self.best_iou = 0.0

    def on_epoch_end(self, epoch, logs=None):
        current_iou = logs.get("val_iou")
        if current_iou is not None and current_iou > self.best_iou:
            if os.path.exists(self.filepath):
                os.remove(self.filepath)
            print(f"\nEpoch {epoch + 1}: IoU improved from {self.best_iou:.4f} to {current_iou:.4f}. Saving U-Net weights.")
            
            self.best_iou = current_iou
            self.model.save_weights(self.filepath)
            # self.model.unet_model.save_weights(self.filepath_unet)

            


def f1_score_metric(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1 - y_pred))

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    return f1

def iou_metric(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return intersection / (union + 1e-7)





def save_plot(history,folder_path,model='teacher'):
    plt.figure(figsize=(20, 6))
    plt.subplot(1,2,1)
    max_acc=np.max(np.array(history.history['val_iou']))
    step=np.argmax(np.array(history.history['val_iou']))
    plt.plot(history.history['iou'],label="Train")
    plt.plot(history.history['val_iou'],label="Val")
    plt.xlabel('Epoch')
    plt.ylabel('IOU')
    plt.title(f'Val IOU: best_IoU: {np.round(max_acc,4)} @ {step}')
    # plt.title('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    min_loss=np.array(history.history['val_loss'])[step]
    plt.plot(history.history['loss'],label="Train")
    plt.plot(history.history['val_loss'],label="Val")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Validation loss:- \n best_loss: {np.round(min_loss,4)} @ {step}')
    plt.legend()
    plt.savefig(f'{folder_path}/{model}.jpg', dpi=300, bbox_inches='tight')


import math
student1_metric= keras.metrics.CategoricalAccuracy()
student2_metric=keras.metrics.CategoricalAccuracy()
mae_metric = keras.metrics.MeanAbsoluteError(name="mae")

class Distiller(keras.Model):
    def __init__(self, vae,unet):
        super(Distiller, self).__init__()
        self.vae = vae
        self.unet = unet
        self.epoch_flag=0
        self.f1_metric = MeanMetricWrapper(f1_score_metric, name="f1_score")
        self.iou_metric = MeanMetricWrapper(iou_metric, name="iou")

        
    def compile(self,optimizer,iou_score,f1_score,loss_fn,mse_loss_fn,kl_loss_fn,alpha=0.1,beta=0.1,
                temperature=3,
    ):
        
        super(Distiller, self).compile(optimizer=optimizer,run_eagerly=True)
        self.loss_fn = loss_fn
        self.mse_loss_fn = mse_loss_fn
        self.kl_loss_fn = kl_loss_fn
        self.iou_score=iou_score
        self.f1_score=f1_score
        self.alpha = alpha
        self.beta=beta
        self.temperature = temperature
    
    def call(self, input):
      dec2_output = self.unet(input)
      return dec2_output

      
    def train_step(self, data):
        # Unpack data
        x, y = data
        z, reconstruction = self.vae(y, training=False)
        with tf.GradientTape(persistent=True) as tape:

            # Forward pass of student
            y_pred = self.unet(x, training=True)
            z_pred, recon_pred = self.vae(y_pred, training=False)
           
            loss = self.loss_fn(y[..., np.newaxis], y_pred)
            shape_loss = self.kl_loss_fn(reconstruction, recon_pred)
            feature_loss = self.mse_loss_fn(z, z_pred)
            total_loss = loss + 0.1*shape_loss
        

        grads = tape.gradient(total_loss, self.unet.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.unet.trainable_variables))
    
        iou=self.iou_score(y[..., np.newaxis],y_pred)
        
        f1=self.f1_score(y[..., np.newaxis],y_pred)
        # student1_iou=iou_metric(y,y_pred)
        
        # student1_f1=f1_score_metric(y,y_pred)
        self.f1_metric.update_state(y, y_pred)
        self.iou_metric.update_state(y, y_pred)
       
        # Return a dict of performance
        # results = {"Accuracy for student 1": m.result() for m in self.metrics}
        results={ 
                "iou": iou, 
                 "f1": f1,
                #  "iou_metric": student1_iou, 
                #  "f1_metric": student1_f1,
                 "f1_score": self.f1_metric.result(),
                "iou_score": self.iou_metric.result()}

        results.update(
            {"loss": total_loss,}
        )
        
      
        return results
   
    @property
    def metrics(self):

        return [student1_metric, student2_metric]
    def test_step(self, data):
        # Unpack the data
        x, y = data

        y_pred = self.unet(x, training=False)
   
        # Calculate the loss
        loss = self.loss_fn(y[..., np.newaxis], y_pred)
    
        # Update the metrics.

        iou=self.iou_score(y[..., np.newaxis], y_pred)
      
        f1=self.f1_score(y[..., np.newaxis],y_pred)
        self.f1_metric.update_state(y, y_pred)
        self.iou_metric.update_state(y, y_pred)
        # student1_iou=iou_metric(y,y_pred)
        
        # student1_f1=f1_score_metric(y,y_pred)
    
        # Return a dict of performance
   
        results={ 
                "iou": iou, 
                 "f1": f1,
                #  "iou_metric": student1_iou, 
                #  "f1_metric": student1_f1,
                 "f1_score": self.f1_metric.result(),
                "iou_score": self.iou_metric.result()}
        results.update({"loss": loss})
        # Return a dict of performance
        return results
    
    # def reset_metrics(self):
    #     self.f1_metric.reset_state()
    #     self.iou_metric.reset_state()


vae.trainable = False 
# In[22]:
# reduce_lr = ReduceLROnPlateau(monitor='val_iou', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
unet= sm.Unet(args.teacher_model,classes=1, activation='sigmoid', encoder_weights='imagenet', encoder_freeze=False)

distiller = Distiller(vae=vae,unet=unet)
    
distiller.compile(
optimizer=keras.optimizers.Adam(learning_rate=0.0001),
#     optimizer=tf.keras.optimizers.SGD(
#     learning_rate=0.001, momentum=0.9, nesterov=False, name="SGD"),
iou_score=sm.metrics.IOUScore(threshold=0.5),
f1_score=sm.metrics.FScore(threshold=0.5),
loss_fn=sm.losses.DiceLoss(smooth=1e-5),
mse_loss_fn=keras.losses.MeanSquaredError(),
kl_loss_fn=keras.losses.KLDivergence(),
alpha=args.alpha,
beta=args.beta,
temperature=2,
)



early_stop = EarlyStopping(
    monitor='val_iou',
    patience=40,
    restore_best_weights=True,
    verbose=1
)
 

filepath=folder_teacher+"/best_vae_unet.hdf5"

start_time_teacher = time.time()
save_callback = SaveBestUNetCallback(filepath)
if run_teacher_model==1:
    history = distiller.fit(train_dataloader, validation_data=val_dataloader, epochs=args.epochs, callbacks=[save_callback])  
    save_plot(history,folder_teacher,'teacher')
else:
    dummy_img  = tf.zeros((1, 256, 256, 3), dtype=tf.float32)

    _ = distiller(dummy_img, training=False)
  
    distiller.load_weights(filepath)


end_time_teacher = time.time()
total_training_time_teacher = end_time_teacher - start_time_teacher

print("***************************  Joint Model Evaluate *****************************************")
distiller.evaluate(test_dataloader)  ########### this function calls the test step
print("***************************************************************************************")





images=[]
masks=[]
for i in range(len(test_dataset)):
    
    image, gt_mask = test_dataset[i]

    images.append(image)
    masks.append(gt_mask)

images=np.array(images)
masks=np.array(masks)



def save_test_outputs(model, images,masks, output_dir, threshold=0.5,unet_only=False):
    os.makedirs(output_dir, exist_ok=True)

    shape_pred = model.predict((images)).round()   ##### this function directs to "call"
   
    bin_preds = shape_pred* 255.0
    gt_masks  = masks * 255.0

    print("Teacher IOU",np.array(sm.metrics.iou_score(masks,tf.squeeze(shape_pred,axis=-1))))
    print("Teacher F1",np.array(sm.metrics.f1_score(masks,tf.squeeze(shape_pred,axis=-1))))
   

    for idx in range(images.shape[0]):
        img = images[idx]
        pred_mask = bin_preds[idx]
        gt_mask   = gt_masks[idx]
        # pred_mask= simplify_contour(clean_and_smooth_mask(pred_mask),max_points=400)

        # Save original RGB
        
        os.makedirs(os.path.join(output_dir,'images/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'images/' ,f"{idx}.png"), img)
        # Save masks
        os.makedirs(os.path.join(output_dir,'gt_mask/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'gt_mask/' ,f"{idx}.png"),   gt_mask)

        os.makedirs(os.path.join(output_dir,'pred/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'pred/' ,f"{idx}.png"), pred_mask)
        # pred_mask = cv2.imread(os.path.join(output_dir,'pred/' ,f"{idx}.png"))

        # Draw and save contours on original
        gt = cv2.Canny(gt_mask.astype(np.uint8),50 , 150)
        pr = cv2.Canny(pred_mask.astype(np.uint8),50 , 150)
        contour1, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
     
        contour2, _ = cv2.findContours(pr, cv2.RETR_EXTERNAL ,cv2.CHAIN_APPROX_NONE)
      
        contour_image = cv2.drawContours(np.copy(img), contour1, -1, (0, 0, 255,), 2)
        contour_image = cv2.drawContours(contour_image, contour2, -1, (255, 0, 0,), 2)
        os.makedirs(os.path.join(output_dir,'contour/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'contour/' ,f"{idx}.png"), contour_image)

 





# Example usage:
# if run_teacher_model:
output_dir = f'{main_folder}/fd_results/teacher/'

# save_test_outputs(distiller,images,masks,output_dir=output_dir,unet_only=True)

################################################################################################################
################################################################################################################
################################################################################################################


global_train_accuracy_s1=[]
global_train_accuracy_s2=[]
global_val_accuracy_s1=[]
global_val_accuracy_s2=[]


global_train_loss_s1=[]
global_train_loss_s2=[]
global_val_loss_s1=[]
global_val_loss_s2=[]
class CustomEarlyStopping(keras.callbacks.Callback):

    def __init__(self, patience=0):
        super(CustomEarlyStopping, self).__init__()
        self.patience = patience
        self.best_weights_s1 = None




    def on_train_begin(self, logs=None):
        # The number of epoch it has waited when loss is no longer minimum.
        self.wait = 0
        # The epoch the training stops at.
        self.stopped_epoch = 0
        # Initialize the best as infinity.
        self.best1 = 0
        self.best2 = 0
        self.best=0
        self.best_epoch_s1=0
        self.best_epoch_s2=0
        self.best_epoch=0

    def on_epoch_end(self, epoch, logs=None):
        
        train_current1 = logs.get("iou_score")
        global_train_accuracy_s1.append(np.round(train_current1,4))
     
        current1 = logs.get("val_iou_score")
        global_val_accuracy_s1.append(np.round(current1,4))
  
        
        
        train_s1_loss = logs.get("loss")
        global_train_loss_s1.append(np.round(train_s1_loss,4))
   
        s1_loss = logs.get("val_loss")
        global_val_loss_s1.append(np.round(s1_loss,4))
      
        
        if epoch%1==0:
          
          plt.figure(figsize=(20, 6))
          plt.subplot(1,2 , 1)
          max_acc_s1=np.max(np.array(global_val_accuracy_s1))
          step_s1=np.argmax(np.array(global_val_accuracy_s1))
          
          plt.plot(global_train_accuracy_s1, label="Train")
          plt.plot(global_val_accuracy_s1,  label="Val")
          plt.xlabel('Epoch')
          plt.ylabel('IOU')
          plt.title(f'Validation IOU:- best_s1:{max_acc_s1} @ {step_s1}')
          # plt.title('Accuracy')
          plt.legend()

          plt.subplot(1, 2, 2)
          min_loss_s1=np.array(global_val_loss_s1)[step_s1]
      
          plt.plot(global_train_loss_s1, label="Train")
          plt.plot(global_val_loss_s1, label="Val")
          
          plt.xlabel('Epoch')
          plt.ylabel('Loss')
          plt.title(f'Validation loss:-best_s1:{min_loss_s1} @ {step_s1}')
          plt.legend()
          

          if SAVE_PLOTS:
              plt.savefig(f'{folder_student1}/{loss_curves}', dpi=300, bbox_inches='tight')
          else:
              plt.show()
          plt.close()
        
        # print(current1)
        flag=0
        if np.greater(current1, self.best1):
            self.wait = 0
        

        if np.greater(current1, self.best1):
            # print("Current 1 ", current1 )
            print(f'\n value of IoU  improved from  {np.round(self.best1,4)} to {np.round(current1,4)}')
            self.best1 = current1
            self.best_epoch_s1=epoch
            self.best_weights_s1 = self.model.get_weights()
            delete_old_files(folder_student1)
            print(f'\n S1 Model save at {self.best_epoch_s1}\n')
            self.model.save_weights(folder_student1+"/student1@:"+str(self.best_epoch_s1))
        else:
            self.wait += 1 
            flag=1   
            # print(f'value of S1 IOU improved from  {self.best1} and S2 IOU {self.best2}')
     
        if flag==0:
            self.wait += 1
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            self.model.stop_training = True
            print("Restoring model weights from the end of the best epoch.")
            self.model.set_weights(self.best_weights_s1)
    
        else:
            print(f'value of IoU not improved  {np.round(self.best1,4)}')
                

    def on_train_end(self, logs=None):
        if self.stopped_epoch > 0:
            print("Epoch %05d: early stopping" % (self.stopped_epoch + 1))




import math
student1_metric= keras.metrics.CategoricalAccuracy()
student2_metric=keras.metrics.CategoricalAccuracy()
mae_metric = keras.metrics.MeanAbsoluteError(name="mae")

class KDDistiller(keras.Model):
    def __init__(self,teacher_unet,student_unet):
        super(KDDistiller, self).__init__()
        self.student_unet = student_unet
        self.teacher_unet = teacher_unet
        self.epoch_flag=0
        self.f1_metric = MeanMetricWrapper(f1_score_metric, name="f1_score")
        self.iou_metric = MeanMetricWrapper(iou_metric, name="iou")
    def compile(self,optimizer,iou_score,f1_score,loss_fn,mse_loss_fn,kl_loss_fn,alpha=0.1,beta=0.1,
                temperature=3,
    ):
        
        super(KDDistiller, self).compile(optimizer=optimizer,run_eagerly=True)
        self.loss_fn = loss_fn
        self.mse_loss_fn = mse_loss_fn
        self.kl_loss_fn = kl_loss_fn
        self.iou_score=iou_score
        self.f1_score=f1_score
        self.alpha = alpha
        self.beta=beta
        self.temperature = temperature
    
    def call(self, input):
      dec2_output = self.student_unet(input)
      return dec2_output

      
    def train_step(self, data):
        # Unpack data
        x, y = data
        teacher_pred = self.teacher_unet(x, training=False)
        with tf.GradientTape(persistent=True) as tape:

            # Forward pass of student
            y_pred = self.student_unet(x, training=True)
           
            loss = self.loss_fn(y[..., np.newaxis], y_pred)
            shape_loss = self.loss_fn(teacher_pred, y_pred)
           
            
            total_loss = loss + 0.2*shape_loss
        

        grads = tape.gradient(total_loss, self.student_unet.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student_unet.trainable_variables))
    
        iou=self.iou_score(y[..., np.newaxis],y_pred)
        
        f1=self.f1_score(y[..., np.newaxis],y_pred)
       
        self.f1_metric.update_state(y, y_pred)
        self.iou_metric.update_state(y, y_pred)
    
        # Return a dict of performance
   
        results={ 
                "iou": iou, 
                 "f1": f1,
                 "f1_score": self.f1_metric.result(),
                "iou_score": self.iou_metric.result()}
        results.update({"loss": loss})
        # Return a dict of performance
        return results
    @property
    def metrics(self):

        return [student1_metric, student2_metric]
    def test_step(self, data):
        # Unpack the data
        x, y = data

        y_pred = self.student_unet(x, training=False)
   
        # Calculate the loss
        loss = self.loss_fn(y[..., np.newaxis], y_pred)
    
        # Update the metrics.
        iou=self.iou_score(y[..., np.newaxis],y_pred)
        
        f1=self.f1_score(y[..., np.newaxis],y_pred)

        self.f1_metric.update_state(y, y_pred)
        self.iou_metric.update_state(y, y_pred)
    
        # Return a dict of performance
   
        results={ 
                "iou": iou, 
                 "f1": f1,
                 "f1_score": self.f1_metric.result(),
                "iou_score": self.iou_metric.result()}
        results.update({"loss": loss})
        # Return a dict of performance
        return results


vae.trainable = False 
# In[22]:
# reduce_lr = ReduceLROnPlateau(monitor='val_iou', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
student_unet= sm.Unet(args.student_model,classes=1, activation='sigmoid', encoder_weights='imagenet', encoder_freeze=False)

KDdistiller = KDDistiller(teacher_unet=distiller,student_unet=student_unet)
    
KDdistiller.compile(
optimizer=keras.optimizers.Adam(learning_rate=0.0001),
#     optimizer=tf.keras.optimizers.SGD(
#     learning_rate=0.001, momentum=0.9, nesterov=False, name="SGD"),
iou_score=sm.metrics.IOUScore(threshold=0.5),
f1_score=sm.metrics.FScore(threshold=0.5),
loss_fn=sm.losses.DiceLoss(smooth=1e-5),
mse_loss_fn=keras.losses.MeanSquaredError(),
kl_loss_fn=keras.losses.KLDivergence(),
alpha=args.alpha,
beta=args.beta,
temperature=2,
)



    
 


start_time_student = time.time()
save_callback = CustomEarlyStopping(args.epochs)
if run_student_model==1:
    history = KDdistiller.fit(train_dataloader, validation_data=val_dataloader, epochs=args.epochs, callbacks=[save_callback])  
    save_plot(history,folder_student1,'student')
else:
    dummy_img  = tf.zeros((1, 256, 256, 3), dtype=tf.float32)

    _ = KDdistiller(dummy_img, training=False)
    path_s1=folder_student1+'/'+get_best_model(folder_student1)[0]
  
    KDdistiller.load_weights(path_s1)

end_time_student = time.time()
total_training_time_student = end_time_student - start_time_student


print("***************************  Joint Model Evaluate *****************************************")
KDdistiller.evaluate(test_dataloader)  ########### this function calls the test step
print("***************************************************************************************")

print(f"Total training time of VAE: {total_training_time/60:.2f} minutes")

print(f"Total training time of Teacher: {total_training_time_teacher/60:.2f} minutes")
print(f"Total training time of Student: {total_training_time_student/60:.2f} minutes")


exit()



images=[]
masks=[]
for i in range(len(final_test_dataset)):
    
    image, gt_mask = final_test_dataset[i]

    images.append(image)
    masks.append(gt_mask)

images=np.array(images)
masks=np.array(masks)



def save_test_outputs(model, images,masks, output_dir, threshold=0.5,unet_only=False):
    os.makedirs(output_dir, exist_ok=True)

    shape_pred = model.predict((images)).round()   ##### this function directs to "call"
   
    bin_preds = shape_pred* 255.0
    gt_masks  = masks * 255.0
     
    print("Student IOU",np.array(sm.metrics.iou_score(masks,tf.squeeze(shape_pred,axis=-1))))
    print("Student F1",np.array(sm.metrics.f1_score(masks,tf.squeeze(shape_pred,axis=-1))))
    for idx in range(images.shape[0]):
        img = images[idx]
        pred_mask = bin_preds[idx]
        gt_mask   = gt_masks[idx]

        # Save original RGB
        
        os.makedirs(os.path.join(output_dir,'images/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'images/' ,f"{idx}.png"), img)
        # Save masks
        os.makedirs(os.path.join(output_dir,'gt_mask/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'gt_mask/' ,f"{idx}.png"),   gt_mask)

        os.makedirs(os.path.join(output_dir,'pred/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'pred/' ,f"{idx}.png"), pred_mask)

        # Draw and save contours on original
        gt = cv2.Canny(gt_mask.astype(np.uint8),50 , 150)
        pr = cv2.Canny(pred_mask.astype(np.uint8),50 , 150)
        contour1, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
     
        contour2, _ = cv2.findContours(pr, cv2.RETR_EXTERNAL ,cv2.CHAIN_APPROX_NONE)
      
        contour_image = cv2.drawContours(np.copy(img), contour1, -1, (0, 0, 255,), 2)
        contour_image = cv2.drawContours(contour_image, contour2, -1, (255, 0, 0,), 2)
        os.makedirs(os.path.join(output_dir,'contour/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'contour/' ,f"{idx}.png"), contour_image)



output_dir = f'{main_folder}/fd_results/student/'

save_test_outputs(KDdistiller,images,masks,output_dir=output_dir,unet_only=True)

