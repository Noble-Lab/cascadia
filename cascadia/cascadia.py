from .depthcharge.data.spectrum_datasets import AnnotatedSpectrumDataset
from .depthcharge.data.preprocessing import scale_to_unit_norm, scale_intensity
from .depthcharge.tokenizers import PeptideTokenizer
import torch
import numpy as np
import pytorch_lightning as pl
import os
import sys
import argparse
from lightning.pytorch import loggers as pl_loggers
from .depthcharge.utils import *
from .model import AugmentedSpec2Pep
from .augment import *
from .utils import write_results
from datetime import datetime
import time
import warnings
import json
warnings.filterwarnings('ignore')

MODEL_HPARAMS = dict(
    d_model=512,
    n_layers=9,
    n_head=8,
    dim_feedforward=1024,
    dropout=0,
)


def select_accelerator(requested='auto'):
  """Pick the Lightning accelerator: CUDA, then Apple MPS, then CPU.

  ``requested`` may be 'auto', 'gpu' (CUDA), 'mps', or 'cpu'.
  """
  if requested != 'auto':
    print(f'Using requested device: {requested}')
    return requested
  if torch.cuda.is_available():
    print('GPU found')
    return 'gpu'
  if torch.backends.mps.is_available():
    print('Apple MPS GPU found')
    return 'mps'
  print('No GPU found - running on cpu')
  return 'cpu'


def dataloader_workers(n_workers):
  """Number of DataLoader worker processes to use.

  macOS and Windows start worker processes with ``spawn``, which requires
  pickling the dataset; the tokenizer's numba typed dictionaries are not
  picklable, so spectra are loaded in the main process there. Linux forks
  the workers instead. Reading batches from the HDF5 index is cheap compared
  to inference, so this costs little.
  """
  return n_workers if sys.platform.startswith('linux') else 0


def load_tokenizer(mods):
  if mods == 'mskb':
    return PeptideTokenizer.from_massivekb(reverse=False, replace_isoleucine_with_leucine=True)
  with open(mods, 'r') as f:
    proforma = json.load(f)
  return PeptideTokenizer.from_proforma(proforma, reverse=False, replace_isoleucine_with_leucine=True)


def load_model(model_ckpt_path, tokenizer, rt_width, max_charge, lr=1e-4):
  """Build an AugmentedSpec2Pep and load weights from a Lightning checkpoint.

  Cascadia checkpoints contain numpy scalars in their optimizer/scheduler
  state, which the ``weights_only=True`` default of ``torch.load`` (PyTorch
  >= 2.6) refuses to unpickle, so the weights are loaded explicitly here.
  """
  checkpoint = torch.load(model_ckpt_path, map_location='cpu', weights_only=False)
  model = AugmentedSpec2Pep(
      rt_width=rt_width,
      tokenizer=tokenizer,
      max_charge=max_charge,
      lr=lr,
      **MODEL_HPARAMS,
  )
  model.load_state_dict(checkpoint['state_dict'])
  return model


def sequence():
  parser=argparse.ArgumentParser()
  parser.add_argument("spectrum_file")
  parser.add_argument("model", type= str, help="A path to a trained Cascadia model checkpoint.")
  parser.add_argument("-o", "--outfile", type= str, default= 'cascadia_results', help="Output file for inference.")
  parser.add_argument("-t", "--score_threshold", type= float, default= 0.8, help="Score threshold for Cascadia predictions.")
  parser.add_argument("-b", "--batch_size", type= int, default= 128, help="Number of spectra to include in a batch. Larger batches are faster on a GPU as long as they fit in memory.")
  parser.add_argument("-w", "--width", type= int, default= 2, help="Number of adjacent scans to use when constructing each augmented spectrum.")
  parser.add_argument("-c", "--max_charge", type= int, default= 4, help="Maximum precursor charge state to consider")
  parser.add_argument("-p", "--modifications", type= str, default= 'mskb', help="A path to a json file containing a list of the PTMs to consider.")
  parser.add_argument("-d", "--device", type= str, default= 'auto', choices=['auto', 'gpu', 'mps', 'cpu'], help="Device to run inference on. 'auto' picks CUDA, then Apple MPS, then CPU.")
  
  args = parser.parse_args(args=sys.argv[2:])

  spectrum_file = args.spectrum_file
  model_ckpt_path = args.model
  results_file = args.outfile
  batch_size = args.batch_size
  score_threshold = args.score_threshold
  augmentation_width = args.width
  max_charge = args.max_charge
  mods = args.modifications
  
  temp_path = os.getcwd() + '/cascadia_' +  datetime.now().strftime("%m-%d-%H-%M-%S")
  os.mkdir(temp_path)
  train_index_filename = temp_path + "/index.hdf5"

  t_start = time.perf_counter()
  print("Augmenting spectra from:", spectrum_file)
  asf_file, isolation_window_size, cycle_time = augment_spectra(spectrum_file, temp_path, max_charge=max_charge)
  t_augment = time.perf_counter()

  tokenizer = load_tokenizer(mods)

  device = select_accelerator(args.device)

  train_dataset = AnnotatedSpectrumDataset(tokenizer, asf_file, index_path=train_index_filename, preprocessing_fn=[scale_intensity(scaling="root"), scale_to_unit_norm])
  train_loader = train_dataset.loader(batch_size=batch_size, num_workers=dataloader_workers(4), pin_memory=(device == 'gpu'))

  if os.path.exists(asf_file):
      os.remove(asf_file)
  t_index = time.perf_counter()

  model = load_model(model_ckpt_path, tokenizer, rt_width=2, max_charge=10)

  print("Running inference on augmented spectra from:", spectrum_file)

  trainer = pl.Trainer(max_epochs=50, log_every_n_steps=1, accelerator=device, devices = 1, logger=False)
  preds = trainer.predict(model, dataloaders=train_loader)
  t_predict = time.perf_counter()

  print("Writing results to:", results_file + '.ssl')

  write_results(preds, results_file, spectrum_file, isolation_window_size, score_threshold, augmentation_width*cycle_time)
  
  os.remove(train_index_filename)
  os.rmdir(temp_path)
  t_end = time.perf_counter()
  print(
      f"Done in {t_end - t_start:.1f}s "
      f"(augmentation {t_augment - t_start:.1f}s, indexing {t_index - t_augment:.1f}s, "
      f"model loading + inference {t_predict - t_index:.1f}s, writing results {t_end - t_predict:.1f}s)"
  )
  
  return parser

def train():
  print("train", sys.argv)
  parser=argparse.ArgumentParser()
  parser.add_argument("train_spectrum_file")
  parser.add_argument("val_spectrum_file")
  parser.add_argument("-m", "--model", type= str, required=False, help="A path to a Cascadia model checkpoint to fine tune.")
  parser.add_argument("-b", "--batch_size", type= int, default= 32, help="Number of spectra to include in a batch.")
  parser.add_argument("-w", "--width", type= int, default= 2, help="Number of adjacent scans to use when constructing each augmented spectrum.")
  parser.add_argument("-c", "--max_charge", type= int, default= 4, help="Maximum precursor charge state to consider.")
  parser.add_argument("-e", "--max_epochs", type= int, default= 10, help="Maximum number of training epochs.")
  parser.add_argument("-lr", "--learning_rate", type= float, default= 1e-5, help="Learning rate for model training.")
  parser.add_argument("-p", "--modifications", type= str, default= 'mskb', help="A path to a json file containing a list of the PTMs to consider.")
  
  args = parser.parse_args(args=sys.argv[2:])

  train_spectrum_file = args.train_spectrum_file
  val_spectrum_file = args.val_spectrum_file
  model_ckpt_path = args.model
  batch_size = args.batch_size
  augmentation_width = args.width
  max_charge = args.max_charge
  max_epochs = args.max_epochs
  lr = args.learning_rate
  mods = args.modifications
  
  device = select_accelerator()
  if device == 'cpu':
    print("No GPU Available - training on CPU will be extremely slow!")

  print("Training on spectra from:", train_spectrum_file)
  print("Validating on spectra from:", val_spectrum_file)
  
  ckpt_path = os.getcwd() + '/checkpoint_' +  datetime.now().strftime("%m-%d-%H:%M:%S")
  os.mkdir(ckpt_path)
  train_index_filename = ckpt_path + "/train_gpu.hdf5"
  val_index_filename = ckpt_path + "/val_gpu.hdf5"

  if os.path.exists(train_index_filename):
    os.remove(train_index_filename)
  if os.path.exists(val_index_filename):
    os.remove(val_index_filename)

  tokenizer = load_tokenizer(mods)

  if '.hdf5' in train_spectrum_file:
    train_dataset = AnnotatedSpectrumDataset(tokenizer, index_path=train_spectrum_file, preprocessing_fn=[scale_intensity(scaling="root"), scale_to_unit_norm])
    val_dataset = AnnotatedSpectrumDataset(tokenizer, index_path=val_spectrum_file, preprocessing_fn=[scale_intensity(scaling="root"), scale_to_unit_norm])
  else:
    train_dataset = AnnotatedSpectrumDataset(tokenizer, train_spectrum_file, index_path=train_index_filename, preprocessing_fn=[scale_intensity(scaling="root"), scale_to_unit_norm]) 
    val_dataset = AnnotatedSpectrumDataset(tokenizer, val_spectrum_file, index_path=val_index_filename, preprocessing_fn=[scale_intensity(scaling="root"), scale_to_unit_norm])
  
  train_loader = train_dataset.loader(batch_size=batch_size, num_workers=dataloader_workers(10), pin_memory=(device == 'gpu'), shuffle=True)
  val_loader = val_dataset.loader(batch_size=batch_size, num_workers=dataloader_workers(10), pin_memory=(device == 'gpu'))

  if model_ckpt_path is None:
    print("Training model from scratch") 
    model = AugmentedSpec2Pep(
        rt_width = augmentation_width,
        tokenizer=tokenizer,
        max_charge=max_charge,
        lr=lr,
        **MODEL_HPARAMS,
    )
    
  else:
    print("Loading model from checkpoint:", model_ckpt_path) 
    model = load_model(model_ckpt_path, tokenizer, rt_width=2, max_charge=max_charge, lr=lr)

  tb_logger = pl_loggers.TensorBoardLogger(save_dir="logs/")
  ckpt_callback = pl.callbacks.ModelCheckpoint(
      dirpath=ckpt_path,
      filename="Cascadia-{epoch}-{step}",
      monitor="Val Pep. Acc.",
      mode='max',
      save_top_k=2
  )
  trainer = pl.Trainer(max_epochs=max_epochs, logger=tb_logger, log_every_n_steps=10000, val_check_interval = 10000, check_val_every_n_epoch=None, callbacks=[ckpt_callback], accelerator=device, devices=1)
  trainer.fit(model, train_loader, val_loader)
  
def main():
  parser=argparse.ArgumentParser()
  parser.add_argument("mode", choices=['sequence', 'train'], help='Which command to call')
  args = parser.parse_args(args=sys.argv[1:2])
  mode = args.mode
  if mode == 'sequence':
    sequence()
  elif mode == 'train':
    train()

if __name__ == '__main__':
    main()