import os
import random
from torch.utils.data import DataLoader
from datasets import UnpairedDataset

def make_loader(ct_dir, mri_dir, subset_size=None, seed=None, batch_size=1, shuffle=False):
    """
    Creates a DataLoader for unpaired CT/MRI images.

    Args:
        ct_dir (str): Directory of CT images.
        mri_dir (str): Directory of MRI images.
        subset_size (int, optional): Number of images to sample. If None, use all.
        seed (int, optional): Random seed for reproducibility.
        batch_size (int): DataLoader batch size.
        shuffle (bool): Shuffle dataset.

    Returns:
        DataLoader
    """

    ct_files = sorted([os.path.join(ct_dir, f) for f in os.listdir(ct_dir)])
    mri_files = sorted([os.path.join(mri_dir, f) for f in os.listdir(mri_dir)])

    if subset_size is not None:
        if seed is not None:
            random.seed(seed)
        ct_files = random.sample(ct_files, min(subset_size, len(ct_files)))
        mri_files = random.sample(mri_files, min(subset_size, len(mri_files)))

    dataset = UnpairedDataset(ct_files, mri_files, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
    return loader



