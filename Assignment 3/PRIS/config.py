import os

# Super parameters
clamp = 2.0
channels_in = 3
log10_lr = -4
lr = 10 ** log10_lr
weight_decay = 1e-5
init_scale = 0.01

# Model:
device_ids = [0]

# Train:
batch_size = 8
cropsize = 224
betas = (0.5, 0.999)
weight_step = 200
gamma = 0.5

# Keep PRIS channel distortions identical to Assignment 3/DenseJIN/config.py.
# JPEG is disabled there; Gaussian noise, blur, and resize are enabled.
use_distortion_pipeline = True
attack_jpeg = False
attack_gaussian_noise = True
attack_blur = True
attack_resize = True
attack_noise_std = 0.01
attack_blur_strength = 0.1
attack_resize_scale = 0.9


def attack_config_dict():
    return {'attacks': {
        'jpeg': attack_jpeg,
        'gaussian_noise': attack_gaussian_noise,
        'blur': attack_blur,
        'resize': attack_resize,
        'noise_std': attack_noise_std,
        'blur_strength': attack_blur_strength,
        'resize_scale': attack_resize_scale,
    }}

# Val:
cropsize_val = 224
batchsize_val = 2
shuffle_val = False
val_freq = 1


# Dataset
_DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'dataset', 'DIV2K', 'prepared_ank'))
TRAIN_PATH = os.path.join(_DATA_ROOT, 'DIV2K_train_HR')
VAL_PATH = os.path.join(_DATA_ROOT, 'DIV2K_valid_HR')
format_train = 'png'
format_val = 'png'

# Display and logging:
loss_display_cutoff = 2.0
loss_names = ['train loss', 'val loss', 'lr', 'attack method']
silent = False
live_visualization = False
progress_bar = True

# Training precision and early stopping
fp16_training = True
patience = 5


# Saving checkpoints:

RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'results')
MODEL_PATH = os.path.join(RESULTS_PATH, 'checkpoints') + os.sep
checkpoint_on_error = True
SAVE_freq = 5

IMAGE_PATH = os.path.join(RESULTS_PATH, 'samples') + os.sep
IMAGE_PATH_host= IMAGE_PATH + 'host/'
IMAGE_PATH_secret = IMAGE_PATH + 'secret/'
IMAGE_PATH_container = IMAGE_PATH + 'container/'
IMAGE_PATH_extracted = IMAGE_PATH + 'extracted/'

