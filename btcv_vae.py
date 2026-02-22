# -*- coding: utf-8 -*-
import os, sys, glob, cv2, time, random, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import albumentations as A
from PIL import Image
import segmentation_models as sm
from segmentation_models import Unet, Linknet, PSPNet, FPN

tf.keras.backend.set_image_data_format('channels_last')

# -----------------------
# Args
# -----------------------
parser = argparse.ArgumentParser()
parser.add_argument("-alpha", "--alpha", type=float, required=True)
parser.add_argument("-beta", "--beta", type=float, required=True)
parser.add_argument("-teacher_model", "--teacher_model", type=str, required=True)
parser.add_argument("-student_model", "--student_model", type=str, required=True)
parser.add_argument("-gpu", "--gpu", default='0', type=str, required=True)
parser.add_argument("-epochs", "--epochs", type=int, required=True)
parser.add_argument("-n", "--seed", type=int, required=True)
parser.add_argument("-s_run", "--s_run", type=int, required=True)
parser.add_argument("-t_run", "--t_run", type=int, required=True)
parser.add_argument("-rerun", "--rerun", type=int, required=False, default=0)
parser.add_argument("-dataset", "--dataset", type=str, required=True)
parser.add_argument("-order", "--order", type=int, required=True)
parser.add_argument("-run_vae", "--run_vae", type=int, required=True)  # 1=train, 0=eval
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
np.random.seed(args.seed)
tf.random.set_seed(args.seed)
random.seed(args.seed)

# -----------------------
# Paths & constants
# -----------------------
NUM_CLASSES = 14  # 0: bg, 1: liver, 2: R-kidney, 3: L-kidney, 4: spleen
IMG_SIZE = (256, 256)
batchsize = 4
seeds = [0,42,200,40]
train_images = np.load("Datasets/btcv-data/data/kaggle_btcv/train_images.npy")
train_masks  = np.load("Datasets/btcv-data/data/kaggle_btcv/train_masks.npy")

val_images   = np.load("Datasets/btcv-data/data/kaggle_btcv/val_images.npy")
val_masks    = np.load("Datasets/btcv-data/data/kaggle_btcv/val_masks.npy")

test_images  = np.load("Datasets/btcv-data/data/kaggle_btcv/test_images.npy")
test_masks   = np.load("Datasets/btcv-data/data/kaggle_btcv/test_masks.npy")

print("Train images shape:", train_images.shape)
print("Train masks shape :", train_masks.shape)

print("Val images shape  :", val_images.shape)
print("Val masks shape   :", val_masks.shape)

print("Test images shape :", test_images.shape)
print("Test masks shape  :", test_masks.shape)

folder_baseline = (
    f'old_VAE/{args.dataset}_saved_model/'
    f'{args.teacher_model}_{args.teacher_model}/{args.alpha}_{args.beta}_{args.seed}/'
)
os.makedirs(folder_baseline, exist_ok=True)

# -----------------------
# Albumentations
# -----------------------
train_tfms = A.Compose([
    A.Resize(width=IMG_SIZE[1], height=IMG_SIZE[0], p=1.0),
    A.HorizontalFlip(p=0.5),
    A.Transpose(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.01, scale_limit=0.04, rotate_limit=0, p=0.25),
])

val_tfms = A.Compose([A.Resize(width=IMG_SIZE[1], height=IMG_SIZE[0], p=1.0)])

# -----------------------
# Preprocessing for backbone (set early!)
# -----------------------
BACKBONE= args.student_model.lower()

preprocess_input = sm.get_preprocessing(BACKBONE)

# -----------------------
# Dataset
# -----------------------
class BTCVDataset:
    """
    Loads data from pre-saved numpy arrays:
      - images.npy : (N, H, W) or (N, H, W, C)
      - masks.npy  : (N, H, W) or (N, H, W, 1)
    Returns (image, mask_onehot) with shapes (H,W,3) and (H,W,NUM_CLASSES)
    """
    def __init__(self, images, masks, transforms=None, preprocessing=None, img_size=(256,256), num_classes=4):
        self.images = images
        self.masks = masks
        self.transforms = transforms
        self.preprocessing = preprocessing
        self.img_size = img_size
        self.num_classes = num_classes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask_ids = self.masks[idx]

        # Ensure channel dimension for image
        if image.ndim == 2:
            image = np.stack([image]*3, axis=-1)   # (H,W,3)

        # Resize if needed
        if image.shape[:2] != self.img_size:
            import cv2
            image = cv2.resize(image, self.img_size[::-1])
            mask_ids = cv2.resize(mask_ids, self.img_size[::-1], interpolation=cv2.INTER_NEAREST)

        # One-hot encode mask
        mask_onehot = tf.one_hot(mask_ids.astype(np.int32), depth=self.num_classes)
        mask_onehot = tf.cast(mask_onehot, tf.float32).numpy()

        # Apply transforms
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask_onehot)
            image, mask_onehot = augmented['image'], augmented['mask']


        return image.astype(np.float32), mask_onehot.astype(np.float32)


# -----------------------
# Keras Sequence
# -----------------------
class Dataloader(keras.utils.Sequence):
    def __init__(self, dataset, batch_size=1, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.dataset))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indexes) / self.batch_size))

    def __getitem__(self, i):
        start = i * self.batch_size
        stop = min((i + 1) * self.batch_size, len(self.indexes))
        batch_idxs = self.indexes[start:stop]

        images, masks = [], []
        for idx in batch_idxs:
            img, m = self.dataset[idx]
            images.append(img)
            masks.append(m)

        image_batch = np.stack(images, axis=0)
        mask_batch = np.stack(masks, axis=0)
        return {"image_input": image_batch, "mask_input": mask_batch}, mask_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

train_dataset = BTCVDataset(train_images, train_masks, transforms=train_tfms, preprocessing=preprocess_input, num_classes=NUM_CLASSES)
val_dataset   = BTCVDataset(val_images, val_masks, transforms=val_tfms, preprocessing=preprocess_input, num_classes=NUM_CLASSES)
test_dataset  = BTCVDataset(test_images, test_masks, transforms=val_tfms, preprocessing=preprocess_input, num_classes=NUM_CLASSES)

# Build dataloaders
train_dataloader = Dataloader(train_dataset, batch_size=batchsize, shuffle=True)
val_dataloader   = Dataloader(val_dataset, batch_size=batchsize, shuffle=False)
test_dataloader  = Dataloader(test_dataset, batch_size=1, shuffle=False)



images=[]
masks=[]
for i in range(len(test_dataset)):
    
    image, gt_mask = test_dataset[i]

    images.append(image)
    masks.append(gt_mask)

images=np.array(images)
masks=np.array(masks)


from tensorflow.keras.metrics import MeanIoU
import tensorflow.keras.backend as K
from tensorflow.keras import layers, models, losses, Input
focal_dice_loss = sm.losses.categorical_focal_dice_loss
cal_iou_score=sm.metrics.IOUScore(threshold=0.5)
cal_dice_coefficient = sm.metrics.FScore(threshold=0.5)
# -----------------------------
# Sampling Layer for VAE
# -----------------------------
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon



def vae_loss_fn(original, reconstruction, z_mean, z_log_var, kl_weight=0.001):
    bce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(original, reconstruction))
    # bce = tf.reduce_mean(focal_dice_loss(original, reconstruction))
    ssim = 1 - tf.reduce_mean(tf.image.ssim(original, reconstruction, max_val=1.0))
    kl = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    return bce + 0.5*ssim + 0.01*kl

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def iou_score(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true = tf.keras.backend.flatten(y_true)
    y_pred = tf.keras.backend.flatten(y_pred)
    
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    dice = (2. * intersection + smooth) / (union + smooth)
    
    return 1 - dice
def binary_focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    y_true = tf.keras.backend.flatten(y_true)
    y_pred = tf.keras.backend.flatten(y_pred)
    
    epsilon = tf.keras.backend.epsilon()
    y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
    
    p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    alpha_factor = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
    focal_weight = alpha_factor * tf.pow(1 - p_t, gamma)
    
    loss = -tf.reduce_mean(focal_weight * tf.math.log(p_t))
    return loss
# def focal_dice_loss(y_true, y_pred, alpha=0.25, gamma=2.0, dice_weight=1.0, focal_weight=1.0):
#     dice = dice_loss(y_true, y_pred)
#     focal = binary_focal_loss(y_true, y_pred, gamma=gamma, alpha=alpha)
#     return dice_weight * dice + focal_weight * focal



input_shape = (256, 256, 1)
latent_dim = 256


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
    attn_map = layers.Dense(spatial_size[0] * spatial_size[1], activation='softmax',
                            name=f'{name_prefix}_attn_dense')(z_pred)
    attn_map = layers.Reshape((spatial_size[0], spatial_size[1], 1),
                              name=f'{name_prefix}_attn_map')(attn_map)
    x = layers.Multiply(name=f'{name_prefix}_attn_modulate')([x, attn_map])
    return x

# --- BUILD MODEL ---
def build_encoder(backbone, input_shape=(256, 256, 1), latent_dim=256, n_classes=NUM_CLASSES):
    # Custom input layer
    inputs = Input(shape=input_shape, name='data')

    # Force connection between `inputs` and the U-Net model
    base_unet = sm.Unet(backbone, input_shape=input_shape,
                        classes=n_classes, activation='softmax', encoder_weights=None)

    base_output = base_unet(inputs)  # <<<<< Connect inputs here

    # Now extract a layer from the base model
    if args.student_model=='mobilenet':
        encoder_output = base_unet.get_layer('conv_pw_11_relu').output
    else:
        encoder_output = base_unet.get_layer('stage4_unit1_relu1').output  # or use functional way
    encoder_func = tf.keras.Model(base_unet.input, encoder_output)
    encoder_output_connected = encoder_func(inputs)

    # Latent vector
    z_avg = layers.GlobalAveragePooling2D(name='z_gap')(encoder_output_connected)

    z_mean = layers.Dense(latent_dim, name="z_mean")(z_avg)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(z_avg)
    z = Sampling()([z_mean, z_log_var])

    return models.Model(inputs, [z, z_mean, z_log_var, encoder_output_connected], name="encoder")






def build_decoder(latent_dim, encoder_feature_shape, n_classes=NUM_CLASSES):
    z_input = Input(shape=(latent_dim,))
    encoder_output_input = Input(shape=encoder_feature_shape)

    x = decoder_block_with_film_attention(encoder_output_input, z_input, filters=512, name_prefix='dec1')
    x = decoder_block_with_film_attention(x, z_input, filters=256, name_prefix='dec2')
    x = decoder_block_with_film_attention(x, z_input, filters=128, name_prefix='dec3')
    feature = decoder_block_with_film_attention(x, z_input, filters=64, name_prefix='dec4')

    final_output = layers.Conv2D(n_classes, 1, activation='softmax', name='seg_output')(feature)

    return models.Model(inputs=[z_input, encoder_output_input], outputs=[final_output,feature], name="decoder")


def feature_cosine_loss(f1, f2):
    f1 = tf.nn.l2_normalize(f1, axis=-1)
    f2 = tf.nn.l2_normalize(f2, axis=-1)
    return 1.0 - tf.reduce_mean(tf.reduce_sum(f1 * f2, axis=-1)) 


cal_iou_score=sm.metrics.IOUScore(threshold=None)
cal_dice_coefficient = sm.metrics.FScore(threshold=None)
def build_vae_model(backbone, input_shape=(IMG_SIZE, IMG_SIZE, NUM_CLASSES), latent_dim=256, n_classes=NUM_CLASSES):
    # Build both encoders
    encoder_mask = build_encoder(backbone, input_shape=input_shape, latent_dim=latent_dim, n_classes=n_classes)
    mask_input = Input(shape=input_shape, name="mask_input")      # e.g. GT mask
    image_input = Input(shape=(256, 256, 3), name="image_input")  # input image
    dummy_input = tf.keras.Input(shape=input_shape)
    _, _, _, encoder_feat = encoder_mask(dummy_input)
    encoder_feat_shape = encoder_feat.shape[1:]
    decoder = build_decoder(latent_dim=latent_dim, encoder_feature_shape=encoder_feat_shape, n_classes=n_classes)
    z_mask, z_mean_mask, z_log_var_mask, encoder_feat_mask = encoder_mask(mask_input)
    # Decode
    reconstructed_mask, decoder_features = decoder([z_mask, encoder_feat_mask])
    # Build VAE model
    vae = tf.keras.Model(inputs=[image_input,mask_input], outputs=[z_mask, reconstructed_mask], name="VAE_Segmentor")
    # reconstruction_loss = focal_dice_loss(mask_input, reconstructed_mask)
    reconstruction_loss = vae_loss_fn(mask_input,reconstructed_mask,z_mean_mask,z_log_var_mask)
    vae.add_loss(reconstruction_loss)
    vae.add_metric(reconstruction_loss, name="recon_loss")
    vae.add_metric(cal_dice_coefficient(mask_input, reconstructed_mask), name='dice_coef')
    vae.add_metric(cal_iou_score(mask_input, reconstructed_mask), name='iou')

    return vae, encoder_mask, decoder

latent_dim = 512  #32
vae_folder = f'shape_saved_models/{args.dataset}_saved_model'
os.makedirs(vae_folder, exist_ok=True)
vae, encoder,decoder= build_vae_model(backbone=args.student_model, input_shape=(256, 256, NUM_CLASSES), latent_dim=latent_dim, n_classes=NUM_CLASSES)

# 2. Compile model
vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4))

if args.run_vae:
    vae.fit(train_dataloader, validation_data=val_dataloader, epochs=args.epochs)
    
    vae.save_weights(f"{vae_folder}/vae_mask_model.h5")
    encoder.save_weights(f"{vae_folder}/vae_encoder_model.h5")
    decoder.save_weights(f"{vae_folder}/vae_decoder_model.h5")
else:
   
    vae.load_weights(f"{vae_folder}/vae_mask_model.h5")
    encoder.load_weights(f"{vae_folder}/vae_encoder_model.h5")
    decoder.load_weights(f"{vae_folder}/vae_decoder_model.h5")

main_folder=f'unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.student_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}'

def create_colored_mask(mask, n_classes=NUM_CLASSES):
    """
    Create a colored visualization of the multiclass mask
    """
    colors = [
        [0, 0, 0],        # 0: Background - Black
        [255, 0, 0],      # 1: Liver - Red
        [0, 255, 0],      # 2: Kidney (Right) - Green
        [0, 0, 255],      # 3: Kidney (Left) - Blue
        [255, 255, 0],    # 4: Spleen - Yellow
        [255, 0, 255],    # 5: Pancreas - Magenta
        [0, 255, 255],    # 6: Aorta - Cyan
        [128, 0, 0],      # 7: IVC - Dark Red
        [0, 128, 0],      # 8: Portal Vein - Dark Green
        [0, 0, 128],      # 9: Stomach - Dark Blue
        [128, 128, 0],    # 10: Gallbladder - Olive
        [128, 0, 128],    # 11: Esophagus - Purple
        [0, 128, 128],    # 12: Adrenal Gland (Right) - Teal
        [255, 128, 0],    # 13: Adrenal Gland (Left) - Orange
    ]
    
    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    
    for class_id in range(n_classes):
        class_mask = (mask == class_id)
        colored_mask[class_mask] = colors[class_id]
    
    return colored_mask



def get_scores(masks, preds):
    n_classes = NUM_CLASSES
    IOU_keras = MeanIoU(num_classes=n_classes)  
    IOU_keras.update_state(masks, preds)
    print("Mean IoU =", IOU_keras.result().numpy())

    values = np.array(IOU_keras.get_weights()).reshape(n_classes, n_classes)
    class_ious = []
    class_dices = []

    for i in range(n_classes):
        TP = values[i, i]
        FP = np.sum(values[:, i]) - TP
        FN = np.sum(values[i, :]) - TP

        # IoU
        denom_iou = TP + FP + FN
        iou = TP / denom_iou if denom_iou > 0 else 0
        class_ious.append(iou)

        # Dice
        denom_dice = (2 * TP) + FP + FN
        dice = (2 * TP) / denom_dice if denom_dice > 0 else 0
        class_dices.append(dice)

        print(f"Class {i}: IoU = {iou:.4f}, Dice = {dice:.4f}")

    mean_iou = np.mean(class_ious)
    mean_dice = np.mean(class_dices)
    print(f"\nMean IoU over {n_classes} classes = {mean_iou:.4f}")
    print(f"Mean Dice over {n_classes} classes = {mean_dice:.4f}")

    return class_ious, class_dices


def save_test_outputs(encoder,decoder, images,masks):
    z_mask, z_mean_mask, z_log_var_mask, encoder_feat_mask = encoder.predict(masks, verbose=0)
    preds, _ = decoder.predict([z_mask, encoder_feat_mask], verbose=0)
    preds = np.argmax(preds, axis=-1)
    masks = np.argmax(masks, axis=-1)
    # print("IOU AND F1 SCORE FROM DECODER")
    # get_scores(masks,preds)
    print("IOU AND F1 SCORE FROM UNET DECODER")
    get_scores(masks,preds)
    
    num_examples = 20
    for i in range(num_examples):
        img = images[i]
        pred_mask = preds[i]
        gt_mask   = masks[i]
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        pred_mask = (pred_mask * (255 // 14)).astype(np.uint8)  # scale classes to [0,255]
        gt_mask = (gt_mask * (255 // 14)).astype(np.uint8)  # scale classes to [0,255]

        axs[0].imshow(masks[i].squeeze(), cmap='gray')
        axs[0].set_title("Original")
        axs[0].axis('off')

        axs[1].imshow(preds[i].squeeze(), cmap='gray')
        axs[1].set_title("Reconstructed")
        axs[1].axis('off')

        plt.tight_layout()
        os.makedirs(main_folder, exist_ok=True)
        fig.savefig(f"{main_folder}/loaded_reconstruction_{i}.png")

        plt.close(fig)




images=[]
masks=[]
for i in range(len(test_dataset)):
    
    image, gt_mask = test_dataset[i]

    images.append(image)
    masks.append(gt_mask)

images=np.array(images)
masks=np.array(masks)
# save_test_outputs(encoder,decoder, images,masks)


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
        # self.f1_metric = MeanMetricWrapper(f1_score_metric, name="f1_score")
        # self.iou_metric = MeanMetricWrapper(iou_metric, name="iou")

        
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
    
    def call(self, input,prediction=False):
        x= input["image_input"]
        y= input["mask_input"]
        dec2_output = self.unet(x)
        return dec2_output

      
    def train_step(self, data):
        # Unpack data
       
        input, _ = data
        x= input["image_input"]
        y= input["mask_input"]
        z, reconstruction = self.vae(input, training=False)
        with tf.GradientTape(persistent=True) as tape:

            # Forward pass of student
            y_pred = self.unet(x, training=True)
            # input_pred= {"image_input": x,"mask_input": y_pred}
            z_pred, recon_pred = self.vae((x,y_pred), training=False)
  
            loss = self.loss_fn(y, y_pred)
            shape_loss = self.kl_loss_fn(reconstruction, recon_pred)
            feature_loss = self.mse_loss_fn(z, z_pred)
            total_loss = loss + 0.1*shape_loss
        

        grads = tape.gradient(total_loss, self.unet.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.unet.trainable_variables))
    
        iou=self.iou_score(y,y_pred)
        
        f1=self.f1_score(y,y_pred)
        results={ 
                "iou": iou, 
                 "f1": f1,
                }

        results.update(
            {"loss": total_loss,}
        )
        
      
        return results
   
    @property
    def metrics(self):

        return [student1_metric, student2_metric]
    def test_step(self, data):
        # Unpack the data
        input, _ = data
        x= input["image_input"]
        y= input["mask_input"]

        y_pred = self.unet(x, training=False)
   
        # Calculate the loss
        loss = self.loss_fn(y, y_pred)
    
        # Update the metrics.

        iou=self.iou_score(y, y_pred)
      
        f1=self.f1_score(y,y_pred)
   
        results={ 
                "iou": iou, 
                 "f1": f1,
                }
        results.update({"loss": loss})
        # Return a dict of performance
        return results
    

vae.trainable = False 
# In[22]:
# reduce_lr = ReduceLROnPlateau(monitor='val_iou', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
unet= sm.Unet(args.teacher_model,classes=NUM_CLASSES, activation='softmax', encoder_weights='imagenet', encoder_freeze=False)

distiller = Distiller(vae=vae,unet=unet)
    
distiller.compile(
optimizer=keras.optimizers.Adam(learning_rate=0.0001),
#     optimizer=tf.keras.optimizers.SGD(
#     learning_rate=0.001, momentum=0.9, nesterov=False, name="SGD"),
iou_score=sm.metrics.IOUScore(threshold=None),
f1_score=sm.metrics.FScore(threshold=None),
loss_fn=sm.losses.DiceLoss(smooth=1e-5),
mse_loss_fn=keras.losses.MeanSquaredError(),
kl_loss_fn=keras.losses.KLDivergence(),
alpha=args.alpha,
beta=args.beta,
temperature=2,
)

run_teacher_model= args.t_run
run_student_model= args.s_run
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_iou',
    patience=40,
    restore_best_weights=True,
    verbose=1
)
 

folder_teacher = f'unet_saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.teacher_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/teacher'    
os.makedirs(folder_teacher,exist_ok=True)
filepath=folder_teacher+"/best_vae_unet.hdf5"

save_callback = SaveBestUNetCallback(filepath)
if run_teacher_model==1:
    history = distiller.fit(train_dataloader, validation_data=val_dataloader, epochs=args.epochs, callbacks=[save_callback])  
    save_plot(history,folder_teacher,'teacher')
else:
    dummy_img  = tf.zeros((1, 256, 256, 3), dtype=tf.float32)
    dummy_mask  = tf.zeros((1, 256, 256, 5), dtype=tf.float32)
    
    _ = distiller(({"image_input": dummy_img,"mask_input": dummy_mask}), training=False)
  
    distiller.load_weights(filepath)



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



def create_colored_mask(mask, n_classes=NUM_CLASSES):
    """
    Create a colored visualization of the multiclass mask
    """
    colors = [
        [0, 0, 0],        # 0: Background - Black
        [255, 0, 0],      # 1: Liver - Red
        [0, 255, 0],      # 2: Kidney (Right) - Green
        [0, 0, 255],      # 3: Kidney (Left) - Blue
        [255, 255, 0],    # 4: Spleen - Yellow
        [255, 0, 255],    # 5: Pancreas - Magenta
        [0, 255, 255],    # 6: Aorta - Cyan
        [128, 0, 0],      # 7: IVC - Dark Red
        [0, 128, 0],      # 8: Portal Vein - Dark Green
        [0, 0, 128],      # 9: Stomach - Dark Blue
        [128, 128, 0],    # 10: Gallbladder - Olive
        [128, 0, 128],    # 11: Esophagus - Purple
        [0, 128, 128],    # 12: Adrenal Gland (Right) - Teal
        [255, 128, 0],    # 13: Adrenal Gland (Left) - Orange
    ]
    
    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    
    for class_id in range(n_classes):
        class_mask = (mask == class_id)
        colored_mask[class_mask] = colors[class_id]
    
    return colored_mask




def get_scores(masks, preds):
    n_classes = NUM_CLASSES
    IOU_keras = MeanIoU(num_classes=n_classes)  
    IOU_keras.update_state(masks, preds)
    print("Mean IoU =", IOU_keras.result().numpy())

    values = np.array(IOU_keras.get_weights()).reshape(n_classes, n_classes)
    class_ious = []
    class_dices = []

    for i in range(n_classes):
        TP = values[i, i]
        FP = np.sum(values[:, i]) - TP
        FN = np.sum(values[i, :]) - TP

        # IoU
        denom_iou = TP + FP + FN
        iou = TP / denom_iou if denom_iou > 0 else 0
        class_ious.append(iou)

        # Dice
        denom_dice = (2 * TP) + FP + FN
        dice = (2 * TP) / denom_dice if denom_dice > 0 else 0
        class_dices.append(dice)

        print(f"Class {i}: IoU = {iou:.4f}, Dice = {dice:.4f}")

    mean_iou = np.mean(class_ious)
    mean_dice = np.mean(class_dices)
    print(f"\nMean IoU over {n_classes} classes = {mean_iou:.4f}")
    print(f"Mean Dice over {n_classes} classes = {mean_dice:.4f}")

    return class_ious, class_dices

def save_test_outputs(model, images,masks, output_dir, threshold=0.5):
    
    reconstruction= model.predict(({"image_input": images, "mask_input": masks}), verbose=0)
    reconstruction = np.argmax(reconstruction, axis=-1)
    masks = np.argmax(masks, axis=-1)
    # print("IOU AND F1 SCORE FROM DECODER")
    # get_scores(masks,preds)
    print("IOU AND F1 SCORE FROM UNET DECODER")
    get_scores(masks,reconstruction)
    
    
    for idx in range(images.shape[0]):
        img = images[idx]
        pred_mask = reconstruction[idx]
        gt_mask   = masks[idx]
        pred_mask = (pred_mask * (255 // 14)).astype(np.uint8)  # scale classes to [0,255]
        gt_mask = (gt_mask * (255 // 14)).astype(np.uint8)  # scale classes to [0,255]
      
        os.makedirs(os.path.join(output_dir,'images/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'images/' ,f"{idx}.png"), img)
        # Save masks
        os.makedirs(os.path.join(output_dir,'gt_mask/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'gt_mask/' ,f"gt_{idx}.png"), gt_mask)

        os.makedirs(os.path.join(output_dir,'pred/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'pred/' ,f"pred_{idx}.png"), pred_mask)

        os.makedirs(os.path.join(output_dir,'pred_colored/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'pred_colored/' ,f"{idx}.png"), cv2.applyColorMap(pred_mask,cv2.COLORMAP_JET))

        os.makedirs(os.path.join(output_dir,'gt_mask_colored/'), exist_ok=True)
        cv2.imwrite(os.path.join(output_dir,'gt_mask_colored/' ,f"{idx}.png"), cv2.applyColorMap(gt_mask,cv2.COLORMAP_JET))
        

folder_teacher = f'saved_models/{args.dataset}_saved_model/{args.teacher_model}_{args.teacher_model}/{str(args.alpha)}_{str(args.beta)}_{str(args.seed)}/teacher'    
results_folder = os.path.join(folder_teacher, "results")
os.makedirs(results_folder, exist_ok=True)
images=[]
masks=[]
for i in range(len(test_dataset)):
    
    image, gt_mask = test_dataset[i]

    images.append(image)
    masks.append(gt_mask)

images=np.array(images)
masks=np.array(masks)
save_test_outputs(distiller,images,masks,output_dir=results_folder)
print(f"Predictions & visualizations saved to: {results_folder}")

