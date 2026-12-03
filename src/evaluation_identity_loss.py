import os
import re
import numpy as np
import csv
import torch
from tqdm import tqdm 
import matplotlib.pyplot as plt

from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure as ssim
from torchmetrics.image.ssim import MultiScaleStructuralSimilarityIndexMeasure as ms_ssim
from torchmetrics.image.psnr import PeakSignalNoiseRatio as psnr
from torchmetrics.image.fid import FrechetInceptionDistance as fid

from dataloader import make_loader
from model import Generator, Discriminator

# Change these to the folder paths for VALIDATION data this time and output path for results
ct_dir = "../data/CT_val_liver_1"
mri_dir = "../data/MRI_val_liver_1"
output_dir = "../outputs"
image_dir = "/app/outputs/training_runs/images"

# Changed to where the checkpoints for the training run using optimised hyperparams are saved
checkpoint_dir = "/app/outputs/training_runs/checkpoints/20260209-210101"

# Save results in a CSV file (renamed)
csv_path = os.path.join(checkpoint_dir, "checkpoint_metrics_identity_1.csv")

csv_header = [
	"epoch", 
	"Cycle SSIM CT",
	"Cycle MS-SSIM CT",
	"Cycle PSNR CT",
	"Cycle SSIM MRI",
	"Cycle MS-SSIM MRI", 
	"Cycle PSNR MRI" ,
	"FID CT",
	"FID MRI"]

with open(csv_path, "w", newline="") as f:
	writer = csv.writer(f)
	writer.writerow(csv_header)

def main():

# Pick best device automatically: CUDA then MPS then CPU

	if torch.cuda.is_available():
		device = torch.device("cuda")
	elif torch.backends.mps.is_available():
		device = torch.device("mps")
	else: 
		device = torch.device("cpu")

	print(f"Using device: {device}")


	# load validation dataset
	val_loader =  make_loader(ct_dir, mri_dir)

	# loop over n checkpoints (option not to do all of the checkpoints, just 10 out of the 100)
	checkpoint_files =[]
	for f in os.listdir(checkpoint_dir):
		if f.startswith("checkpoint_epoch") and f.endswith(".pt"):
			match = re.search(r"epoch_(\d+)",f)
			if match:
				epoch_number = int(match.group(1))
				checkpoint_files.append((epoch_number, f))
	
	checkpoint_files = sorted(checkpoint_files, key= lambda x:x[0])
	#print(checkpoint_files)
	
	nth_epoch = 10 # don't use all epochs to evaluate, use every nth_epoch
	n_image_samples = 3 # number of images to visualise

	nth_checkpoints = [(i, f) for i, f in checkpoint_files if i % nth_epoch == 0]	
	#print("nth checkoints", nth_checkpoints)

	
	# Create Generators
	G = Generator().to(device)
	F = Generator().to(device)

        # initialise metrics (calculate later in loop for each checkpoint)
	metric_ssim = ssim(data_range=1.0).to(device)
	metric_ms_ssim = ms_ssim(data_range=1.0).to(device)
	metric_psnr = psnr(data_range=1.0).to(device)
	fid_CT = fid().to(device)
	fid_MRI = fid().to(device)

	# run evaluation
	for epoch, checkpoint_no in nth_checkpoints:
		print(f"Evaluating checkpoint: {checkpoint_no}")

		# Load checkpoint
		checkpoint = torch.load(os.path.join(checkpoint_dir, checkpoint_no), map_location=device)
		print(f"Loading Epoch {epoch} Checkpoint {checkpoint_no}")
		G.load_state_dict(checkpoint['G_state_dict'])
		F.load_state_dict(checkpoint['F_state_dict'])
		print(f"Loaded checkpoint {checkpoint_no} Epoch {epoch}")
		
		G.eval()
		F.eval()

		# Metrics storage (there are all volume metrics)

		ssim_CT, ms_ssim_CT, psnr_CT, ssim_MRI, ms_ssim_MRI, psnr_MRI = [],[],[],[],[],[]


		#reset FID between each epoch
		fid_CT.reset()
		fid_MRI.reset()

		with torch.no_grad():
			for batch_idx, batch in enumerate(tqdm(val_loader, desc=f"Evaluating epoch {epoch}")):
				real_CT = batch['A'].to(device)
				real_MRI = batch['B'].to(device)

				fake_MRI = G(real_CT)
				fake_CT = F(real_MRI)
			
				rec_CT = F(fake_MRI)
				rec_MRI = G(fake_CT)

				ssim_CT.append(metric_ssim(rec_CT, real_CT).item())
				ssim_MRI.append(metric_ssim(rec_MRI, real_MRI).item())

				ms_ssim_CT.append(metric_ms_ssim(rec_CT, real_CT).item())
				ms_ssim_MRI.append(metric_ms_ssim(rec_MRI, real_MRI).item())

				psnr_CT.append(metric_psnr(rec_CT, real_CT).item())
				psnr_MRI.append(metric_psnr(rec_MRI, real_MRI).item())


				# Change images to uint8 for FID to work
				real_CT_8 = (real_CT.clamp(0,1)*255).to(torch.uint8)
				rec_CT_8 = (rec_CT.clamp(0,1)*255).to(torch.uint8)

				real_MRI_8 = (real_MRI.clamp(0,1)*255).to(torch.uint8)
				rec_MRI_8 = (rec_MRI.clamp(0,1)*255).to(torch.uint8)

				fid_CT.update(real_CT_8, real=True)
				fid_CT.update(rec_CT_8, real=False)

				fid_MRI.update(real_MRI_8, real=True)
				fid_MRI.update(rec_MRI_8, real=False)

				# save a number of images (n_image_samples)
				if batch_idx == 0:
					for i in range(min(n_image_samples, real_CT.size(0))):

						r_CT = real_CT[i].detach().cpu()
						f_MRI = fake_MRI[i].detach().cpu()
						re_CT = rec_CT[i].detach().cpu()

						r_MRI = real_MRI[i].detach().cpu()
						f_CT = fake_CT[i].detach().cpu()
						re_MRI = rec_MRI[i].detach().cpu()


						# Convert (3,H,W) to (H,W,3) for matplotlib

						if r_CT.ndim == 3 and r_CT.shape[0] ==3:
							r_CT = r_CT.permute(1,2,0)

						if f_MRI.ndim == 3 and f_MRI.shape[0] ==3:
							f_MRI = f_MRI.permute(1,2,0)

						if re_CT.ndim == 3 and re_CT.shape[0] ==3:
							re_CT = re_CT.permute(1,2,0)

						if r_MRI.ndim == 3 and r_MRI.shape[0] ==3:
							r_MRI = r_MRI.permute(1,2,0)

						if f_CT.ndim ==3 and f_CT.shape[0] ==3:
							f_CT = f_CT.permute(1,2,0)

						if re_MRI.ndim ==3 and re_MRI.shape[0]==3:
							re_MRI = re_MRI.permute(1,2,0)

						# change scale from [-1,1] to [0,1]
						r_CT = (r_CT + 1)/2
						f_MRI = (f_MRI +1)/2
						re_CT = (re_CT +1)/2

						r_MRI = (r_MRI +1)/2
						f_CT = (f_CT +1)/2
						re_MRI = (re_MRI+1)/2

						r_CT = r_CT.squeeze()
						f_MRI = f_MRI.squeeze()
						re_CT = re_CT.squeeze()
						r_MRI = r_MRI.squeeze()
						f_CT = f_CT.squeeze()
						re_MRI = re_MRI.squeeze()

						fig, axes = plt.subplots(2,3, figsize=(9,6))

						axes[0,0].imshow(r_CT, cmap='gray')
						axes[0,0].set_title("Real CT")

						axes[0,1].imshow(f_MRI, cmap='gray')
						axes[0,1].set_title("Synthetic MRI") 

						axes[0,2].imshow(re_CT, cmap='gray')
						axes[0,2].set_title("Reconstructed CT") 

						axes[1,0].imshow(r_MRI, cmap='gray')
						axes[1,0].set_title("Real MRI") 

						axes[1,1].imshow(f_CT, cmap='gray')
						axes[1,1].set_title("Synthetic CT") 

						axes[1,2].imshow(re_MRI, cmap='gray')
						axes[1,2].set_title("Reconstructed MRI")

						for ax in axes.flat:
							ax.axis("off")
						plt.tight_layout()
						plt.savefig(f"{image_dir}/epoch_{epoch}.png",dpi=300)
						plt.close()


		av_ssim_CT = np.mean(ssim_CT)
		av_ms_ssim_CT = np.mean(ms_ssim_CT)
		av_psnr_CT = np.mean(psnr_CT)
		av_ssim_MRI = np.mean(ssim_MRI)
		av_ms_ssim_MRI = np.mean(ms_ssim_MRI)
		av_psnr_MRI = np.mean(psnr_MRI)
		fid_CT_value = fid_CT.compute().item()
		fid_MRI_value = fid_MRI.compute().item()

		metrics = {
			"Cycle SSIM CT": round(av_ssim_CT, 4),
			"Cycle MS-SSIM CT": round(av_ms_ssim_CT, 4),
			"Cycle PSNR CT": round(av_psnr_CT, 2),
			"Cycle SSIM MRI": round(av_ssim_MRI, 4),
			"Cycle MS-SSIM MRI": round (av_ms_ssim_MRI, 4),
			"Cycle PSNR MRI": round(av_psnr_MRI, 2),
			"FID CT": round(fid_CT_value, 1),
			"FID MRI": round(fid_MRI_value, 1)}

		# Print averaged metrics
		print(f"Epoch {epoch}  metrics:")
		for key, value in metrics.items():
			print(f" {key}: {value:.4f}")


	
		# save metrics (write to .csv with one row per checkpoint)
		with open(csv_path, "a", newline="") as f:
			writer = csv.writer(f)
			writer.writerow([
				epoch, 
				metrics["Cycle SSIM CT"],
				metrics["Cycle MS-SSIM CT"],
				metrics["Cycle PSNR CT"],
				metrics["Cycle SSIM MRI"],
				metrics["Cycle MS-SSIM MRI"],
				metrics["Cycle PSNR MRI"],
				metrics["FID CT"],
				metrics["FID MRI"]])
		print(f"Saved metrics for epoch {epoch} to CSV")
	

if __name__ =="__main__":

	main()
