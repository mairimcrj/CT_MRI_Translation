import os
from datetime import datetime
import torch
import torch.nn as nn
import shutil
import matplotlib.pyplot as plt
import numpy as np

def dir_exists(*dirs):
    """ check that the directories exist, if not make them)"""
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def make_dirs(base_dir, trial=None):
    """ creates checkpoint, image and log directories for each training run for optunal and normal runs """
    
    if trial is not None:
        trial_id = f"trial_{trial.number:03d}"  # Optuna Trial
        checkpoints_base = os.path.join(base_dir, 'optuna_trials', 'checkpoints')
        images_base = os.path.join(base_dir, 'optuna_trials', 'images')
        logs_base = os.path.join(base_dir, 'optuna_trials', 'logs')

    else:
        trial_id = datetime.now().strftime("%Y%m%d-%H%M%S")  # Manual Run
        checkpoints_base = os.path.join(base_dir,'training_runs','checkpoints')
        images_base = os.path.join(base_dir,'training_runs','images')
        logs_base = os.path.join(base_dir,'training_runs','logs')

    # create directories if they don't already exist
    dir_exists(checkpoints_base, images_base, logs_base)

    # Create trial/run specific directories
    checkpoint_dir = os.path.join(checkpoints_base, trial_id)
    image_dir = os.path.join(images_base, trial_id)
    log_dir = os.path.join(logs_base, trial_id)
    dir_exists(checkpoint_dir, image_dir, log_dir)


    return checkpoint_dir, image_dir, log_dir


def weights_init(m):
    """ Weight initialization function (weights used in Zhu et al)
	not used if resuming from a checkpoint - use weights stored"""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        if hasattr(m,'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 0.0, 0.02) # mean=0 s.d.=0.2
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif classname.find("InstanceNorm2d") != -1:
        if hasattr(m,'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02) #mean=1 s.d.=0.02
        if hasattr(m,'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0)

def save_checkpoint(checkpoint_dir, epoch, G, F, D_CT, D_MRI, optimizer_G, optimizer_D_CT, optimizer_D_MRI, scaler_G=None, scaler_D=None, val_loss_G=float('inf'), is_latest=True):
    """ Save checkpoint for a training epoch"""
        
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1:03d}.pt")
        
    torch.save({
        'epoch': epoch,
        'G_state_dict': G.state_dict(),
        'F_state_dict': F.state_dict(),
        'D_CT_state_dict': D_CT.state_dict(),
        'D_MRI_state_dict': D_MRI.state_dict(),
        'optimizer_G_state_dict': optimizer_G.state_dict(),
        'optimizer_D_CT_state_dict': optimizer_D_CT.state_dict(),
        'optimizer_d_MRI_state_dict': optimizer_D_MRI.state_dict(),
        'scaler_G': scaler_G.state_dict() if scaler_G else None,
        'scaler_D': scaler_D.state_dict() if scaler_D else None,
        'val_loss_G': val_loss_G
    }, checkpoint_path)
	
    if is_latest:
        latest_checkpoint = os.path.join(checkpoint_dir, "latest_checkpoint.pt")

        shutil.copy(checkpoint_path, latest_checkpoint)
        print(f"Latest checkpoint saved at: {latest_checkpoint}")
    print(f"Checkpoint saved at: {checkpoint_path}")
    return checkpoint_path

def log_loss(
    epoch, 
    running_loss_G, 
    running_loss_D_CT, 
    running_loss_D_MRI,
    num_batches, 
    writer=None,
    loss_iden=None):


    """
    Logs average losses to TensorBoard logs per epoch and prints them.
    """

    # avoids dividing by 0 if there are no batches left
    if num_batches == 0:
        print(f"Warning: No batches found for epoch {epoch}")
        return
    
    av_loss_G = running_loss_G / num_batches
    av_loss_D_CT = running_loss_D_CT / num_batches
    av_loss_D_MRI = running_loss_D_MRI / num_batches    

    print(f"Epoch: {epoch} Av G_loss: {av_loss_G:.4f} Av D_CT_loss: {av_loss_D_CT:.4f} Av D_MRI_loss: {av_loss_D_MRI:.4f}")
     
    if writer is not None:
        writer.add_scalar("Loss/G", av_loss_G, epoch)
        writer.add_scalar("Loss/D_CT", av_loss_D_CT, epoch)
        writer.add_scalar("Loss/D_MRI", av_loss_D_MRI, epoch)

    if loss_iden is not None:
        writer.add_scalar("Identity Loss", loss_iden/num_batches, epoch)


def resume_checkpoint(checkpoint_dir, G, F, D_CT, D_MRI, optimizer_G=None,optimizer_D_CT=None,optimizer_D_MRI=None, scaler_G=None, scaler_D=None, device=None,resume=False):
    """Finds if a checkpoint exists, loads and resumes training from the checkpoint
    resume: True/False passed in from the main training function.
    Returns:
	start_epoch: integer value of starting epoch
        best_val_loss (float): Best validation loss loaded from checkpoint if there is one ('inf') if starting from scratch"""
    
    latest_checkpoint = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    
    if resume and os.path.exists(latest_checkpoint):
        print(f"Resuming from checkpoint: {latest_checkpoint}")
        
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        start_epoch = checkpoint.get('epoch', 0) + 1
        G.load_state_dict(checkpoint.get('G_state_dict', G.state_dict()))
        F.load_state_dict(checkpoint.get('F_state_dict', F.state_dict()))
        D_CT.load_state_dict(checkpoint.get('D_CT_state_dict', D_CT.state_dict()))
        D_MRI.load_state_dict(checkpoint.get('D_MRI_state_dict', D_MRI.state_dict()))
        
        if optimizer_G is not None:
            optimizer_G.load_state_dict(checkpoint.get('optimizer_G_state_dict', optimizer_G.state_dict()))
        
        if optimizer_D_CT is not None:
            optimizer_D_CT.load_state_dict(checkpoint.get('optimizer_D_CT_state_dict', optimizer_D_CT.state_dict()))
        if optimizer_D_MRI is not None:
            optimizer_D_MRI.load_state_dict(checkpoint.get('optimizer_D_MRI_state_dict', optimizer_D_MRI.state_dict()))
        
        if scaler_G is not None:
            scaler_G.load_state_dict(checkpoint.get('scaler_G', scaler_G.state_dict()))
        if scaler_D is not None:
            scaler_D.load_state_dict(checkpoint.get('scaler_D', scaler_D.state_dict()))
        
        best_val_loss = checkpoint.get('val_loss_G', float('inf'))
        print(f"Checkpoint loaded. Resuming from epoch {start_epoch}, best val loss: {best_val_loss}")
    
    else:
        print("No checkpoint found. Starting from scratch.")
        start_epoch = 0
        best_val_loss = float('inf')

    return start_epoch, best_val_loss

def tensor_to_numpy(img):
	""" 
	Converts a PyTorch tensor to NumPy array in range [0,1]
	
	Ags:
		img: torch.Tensor (C, H, W) # RGB
		img: torch.Tensor (H,W) # grayscale
	Returns:
		numpy array  (H,W) # grayscale
		
	"""

	if img.dim() ==3: # C, H, W
		img = img.detach().cpu()
		img = (img + 1) /2 # scale [-1,1] to [0,1]
		img = img.clamp(0,1)
		img = img.permute(1,2,0).numpy()
		if img.shape[2] == 1:
			img = img[:,:,0]

	elif img.dim() ==2: # H, W
		img = img.detach().cpu()
		img = (img + 1) /2 
		img = img.clamp(0,1)
		img = img.numpy()

	else:
		raise ValueError(f"Unsupported tensor shape: {img.shape}")
    
	return img
	

def save_images(
	real_CT, fake_MRI, rec_CT,
	real_MRI, fake_CT, rec_MRI,
	image_dir, filename, max_images=4, figsize=(12,8)
	):
	
	"""Saves side by side cycle images with a limit of max_images"""
	
	# Limit to max_images of saved images
	B_CT = min(real_CT.size(0), max_images)
	B_MRI = min(real_MRI.size(0), max_images)

   
        # CT to MRI to CT
	for i in range(B_CT):
		fig, axes = plt.subplots(nrows=2, ncols=3, figsize=figsize)

		axes[0,0].imshow(tensor_to_numpy(real_CT[i]), cmap="gray")
		axes[0,0].set_title("Real CT")
		axes[0,0].axis("off")

		axes[0,1].imshow(tensor_to_numpy(fake_MRI[i]),cmap="gray")
		axes[0,1].set_title("Fake MRI")
		axes[0,1].axis("off")

		axes[0,2].imshow(tensor_to_numpy(rec_CT[i]),cmap="gray")
		axes[0,2].set_title("Reconstructed CT")
		axes[0,2].axis("off")

	# MRI to CT to MRI

		axes[1,0].imshow(tensor_to_numpy(real_MRI[i]),cmap="gray")
		axes[1,0].set_title("Real MRI")
		axes[1,0].axis("off")

		axes[1,1].imshow(tensor_to_numpy(fake_CT[i]),cmap="gray")
		axes[1,1].set_title("Fake CT")
		axes[1,1].axis("off")

		axes[1,2].imshow(tensor_to_numpy(rec_MRI[i]),cmap="gray")
		axes[1,2].set_title("Reconstructed MRI")
		axes[1,2].axis("off")

		plt.tight_layout()
		save_path = os.path.join(image_dir, f"{filename}_set{i+1}.png")
		plt.savefig(save_path, bbox_inches="tight")
		plt.close(fig)
		print(f"Saved cycle images: {save_path}")

