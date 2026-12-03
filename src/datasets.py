import os
import random
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class UnpairedDataset(Dataset):
	def __init__(self, dir_A, dir_B, seed=None):
		
		"""
		Input: dir_A, dir_B can be either directories or lists of file paths
		random seed can be input for reproducibility in hyperparameter tuning experiments or validation
		Returns a dictionary of tensors A and B for both modalities
		"""
		self.seed = seed
		
		# transform (resize and normalise)
                        
		self.transform = transforms.Compose([
		transforms.Resize((256, 256)),        # Resize images to 256 x 256
		transforms.ToTensor(),                # Convert to Tensor
		transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))  # Normalise
		])  

        	# Directory input
		if isinstance(dir_A, str) and isinstance(dir_B, str):
			self.A_paths = sorted([os.path.join(dir_A, f) for f in os.listdir(dir_A) if f.endswith('.png')])
			self.B_paths = sorted([os.path.join(dir_B, f) for f in os.listdir(dir_B) if f.endswith('.png')])
        	
		# list input
		else:
			self.A_paths = dir_A
			self.B_paths = dir_B
		
		if len(self.A_paths) == 0 or len(self.B_paths) == 0:
			raise ValueError("No images found in dir_A or dir_B")
	
		self.len_dataset = min(len(self.A_paths), len(self.B_paths))
		
                        
		# Deterministic shuffle for validation
		if self.seed is not None:
			rng = random.Random(self.seed)
			rng.shuffle(self.B_paths)

	def __len__(self):
       		return self.len_dataset

	def __getitem__(self, idx):
		# Select image A (deterministic selection for A )	
		A_path = self.A_paths[idx % len(self.A_paths)]
	
		# Select image B
		if self.seed is None:
			# Use this for random training (random selection for B, no seed
			B_path = random.choice(self.B_paths)
		else:
	  		# Use this for validation (deterministic selection for B)		   
			B_path = self.B_paths[idx % len(self.B_paths)]


                # Safely open images (skip malformed images)
		try:

			# Convert Grayscale to 3-channel RGB
			A_img = Image.open(A_path).convert('RGB')
		except Exception as e:
			print(f"Warning: failed to load {A_path}: {e}")
			A_img = Image.new('RGB', (256,256)) # black image

		try:
			B_img = Image.open(B_path).convert('RGB')
		except Exception as e:
			print(f"Warning: failed to load {B_path}: {e}")
			B_img = Image.new('RGB', (256,256)) 

        		# Apply transform
		A = self.transform(A_img)
		B = self.transform(B_img)
      
		return {
 			'A': A,
			'B': B,
 			'A_path': A_path,
			'B_path': B_path
        		}

