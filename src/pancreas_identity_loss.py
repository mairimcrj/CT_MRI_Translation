import os
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler

from model import Generator, Discriminator
from dataloader import make_loader
from train import train
# import helper functions and from  utils.py
from utils import make_dirs, weights_init, resume_checkpoint

# Change these to the folder paths for training and output path for results
ct_dir = "../data/Panc_CT_Train"
mri_dir = "../data/Panc_MRI_Train"
output_dir = "../outputs"

def main():

# Pick best device automatically: CUDA then MPS then CPU

	if torch.cuda.is_available():
		device = torch.device("cuda")
	elif torch.backends.mps.is_available():
		device = torch.device("mps")
	else: 
		device = torch.device("cpu")

	print(f"Using device: {device}")


	# AMP (Automatic Mixed Precision) define scalers only if device supports scalers
	if device.type == "cuda":
		scaler_G = GradScaler()  # For generators F and G
		scaler_D = GradScaler()  # For discriminators D_CT and D_MRI
	else:
		scaler_G = None
		scaler_D = None

	# Initialise model (Generators and Discriminators)
	G = Generator().to(device)  # G translates CT to MRI
	F = Generator().to(device)  # F translates MRI to CT
	D_CT = Discriminator().to(device)  # Classify CT images real/fake
	D_MRI = Discriminator().to(device)  # Classify MRI images real/fake


	# Loss functions
	criterion_GAN = torch.nn.MSELoss()
	criterion_cycle = torch.nn.L1Loss()
	criterion_identity = torch.nn.L1Loss() # if using identity loss (use for fine tuning model with tumour datasets)
	lambda_cycle = 10 #10.900528743480475 

	# Optimizes (set these to the tuned hyperparameters) old values #lr=7.605187806065075e-05, betas=(0.6816130204857581, 0.9354238268092144))
	optimizer_G = optim.Adam(list(G.parameters()) + list(F.parameters()), lr=0.0002, betas=(0.5, 0.999))
	optimizer_D_CT = optim.Adam(D_CT.parameters(), lr=0.0002, betas=(0.5,0.999))  
	optimizer_D_MRI = optim.Adam(D_MRI.parameters(), lr=0.0002, betas=(0.5,0.999))  

	# resume from checkpoint if there is one	
	resume = False # Change this to true if resuming training
	checkpoint_base_dir = os.path.join(output_dir, "training_runs", "checkpoints")
	if resume:
		start_epoch, best_val_loss, checkpoint_dir, image_dir, log_dir = resume_checkpoint(
			checkpoint_base_dir,
			G, F, D_CT, D_MRI,
			optimizer_G= optimizer_G,
			optimizer_D_CT=optimizer_D_CT,
			optimizer_D_MRI=optimizer_D_MRI,
			scaler_G=scaler_G,
			scaler_D=scaler_D,
			device=device,
			resume=resume,
		)


		image_dir = checkpoint_dir.replace("checkpoints", "images")
		log_dir = checkpoint_dir.replace("checkpoints", "logs")

	else:
		checkpoint_dir, image_dir, log_dir = make_dirs(output_dir)
		start_epoch = 0
		best_val_loss = float('inf')

	print(f"Checkpoint directory: {checkpoint_dir}")
	print(f"Image directory: {image_dir}")
	print(f"Log directory: {log_dir}")


        # dataloader
	train_loader = make_loader(ct_dir, mri_dir)

        # pick a small batch for visualisation
	vis_batch_size = 4
	vis_loader = make_loader(ct_dir, mri_dir, subset_size=vis_batch_size)
	fixed_batch = next(iter(vis_loader))
	vis_real_CT = fixed_batch['A'].to(device)
	vis_real_MRI = fixed_batch['B'].to(device)

	
	# call training function
	train(
		G, F, D_CT, D_MRI,
		train_loader, 
		num_epochs = 100, # change this if running for more/less epochs
		optimizer_G=optimizer_G,
		optimizer_D_CT=optimizer_D_CT,
		optimizer_D_MRI=optimizer_D_MRI,
		criterion_GAN=criterion_GAN,
		criterion_cycle=criterion_cycle,
		lambda_cycle=lambda_cycle,
		criterion_identity=criterion_identity,
		device=device,
		checkpoint_dir=checkpoint_dir,
		image_dir=image_dir,
		log_dir=log_dir,
		scaler_G=scaler_G,
		scaler_D=scaler_D,
		vis_real_CT=vis_real_CT,
		vis_real_MRI=vis_real_MRI,
		resume=resume,
		identity_loss = True, # Changed to True here as need to include identity_loss
		lambda_identity = 3,
    	)
	


# run main when executing the script directly (can import to Jupyter without running)
if __name__ == "__main__":
    main()

