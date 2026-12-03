import os
import shutil
import torch
import random
from torch.utils.tensorboard import SummaryWriter

from utils import weights_init, make_dirs, resume_checkpoint, save_checkpoint, log_loss, save_images

# Training function (fast with no validation or image saving)

def train(
    G, F, D_CT, D_MRI,
    train_loader,
    num_epochs,
    optimizer_G, optimizer_D_CT, optimizer_D_MRI,
    criterion_GAN, criterion_cycle, lambda_cycle,criterion_identity,
    device,
    checkpoint_dir,
    image_dir,
    log_dir=None,
    writer=None,
    resume=True,
    scaler_G=None,
    scaler_D=None,
    vis_real_CT=None,
    vis_real_MRI=None,
    start_epoch=0,
    best_val_loss=float('inf'),
    identity_loss = False,
    lambda_identity=0,
):
    """
    Trains the CycleGAN model for CT/MRI synthesis.

    AMP
    Logs losses every epoch to TensorBoard
    Doesn't compute FID during training (do this later offline)
    Resumes from checkpoint if it exists (optional, don't use for Hyperparameter tuning)
    Saves best model according to val loss and latest checkpoint.


    Args:
        G, F: Generator models
        D_CT, D_MRI: Discriminator models
        train_loader: PyTorch DataLoader
        num_epochs: total number of epochs
        optimizer_G, optimizer_D_CT, optimizer_D_MRI: optimizers
        criterion_GAN, criterion_cycle: loss functions
        lambda_cycle: weight for cycle consistency loss
        device: CUDA/MPS/CPU
        checkpoint_dir: path to save checkpoints
        image_dir: path to save generated images
        log_dir: path to save tensorboard logs
        scaler_G, scaler_D: AMP scalers
        start_epoch: resume training from this epoch
        image_freq: frequency to save generated images
        best_val_loss: best validation loss
        identity_loss =  Default is False 
        lambda_identity = lambda from the identity loss usually inrange 2-5 defaults to 0

    """
    print("train steps/epoch:", len(train_loader))

    # set up tensorboard writer
    if writer is None and log_dir is not None:
        writer = SummaryWriter(log_dir=log_dir)

    # resume or initialise weights
    if resume:
        start_epoch, best_val_loss, checkpoint_dir, image_dir, log_dir = resume_checkpoint(
            checkpoint_dir,
            G, F, D_CT, D_MRI, 
            optimizer_G, optimizer_D_CT, optimizer_D_MRI, 
            scaler_G, scaler_D, 
            device, 
            resume
        )
    else:
        # Initialise weights if starting from scratch resume=False
        print("Initialising weights from scratch") 
        G.apply(weights_init)
        F.apply(weights_init)
        D_CT.apply(weights_init)
        D_MRI.apply(weights_init)
        start_epoch, best_val_loss = 0, float('inf')


    # check if using AMP (definied in main.py)
    use_amp = scaler_G is not None and scaler_D is not None
    if use_amp:
        print("Using Automatic Mixed Precision (AMP)")
    else:
        print("Using float 32")

    amp_device = "cuda" if device.type == "cuda" else "cpu"
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

     
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Shuffle training dataset according to B_paths
        if hasattr(train_loader.dataset, 'B_paths'):
            train_loader.dataset.B_paths = random.sample(train_loader.dataset.B_paths, len(train_loader.dataset.B_paths))
        print(f"\nEpoch {epoch}/{num_epochs-1}")

        G.train()
        F.train()
        D_CT.train()
        D_MRI.train()

        # initialise running losses at the start of each epoch
        running_loss_G = 0.0
        running_loss_D_CT = 0.0
        running_loss_D_MRI = 0.0
        running_loss_iden = 0.0
        num_batches = 0 # use this in log_loss to average losses

        for i, batch in enumerate(train_loader):
            num_batches +=1
 
            real_CT = batch['A'].to(device)
            real_MRI = batch['B'].to(device)

            optimizer_G.zero_grad(set_to_none=True)
            optimizer_D_CT.zero_grad(set_to_none=True)
            optimizer_D_MRI.zero_grad(set_to_none=True)

            # initialise losses
            loss_G = None
            loss_D_CT = None
            loss_D_MRI = None 

            if use_amp:
                with torch.amp.autocast(device_type=amp_device,dtype=amp_dtype):

                    # Train Generators G and F 
                    # forward pass

                    fake_MRI = G(real_CT)
                    fake_CT = F(real_MRI)
                    rec_CT = F(fake_MRI)
                    rec_MRI = G(fake_CT)

                    #identity loss (if using)
                    if identity_loss:
                        iden_CT = F(real_CT)
                        iden_MRI = G(real_MRI)
                        loss_iden = criterion_identity(iden_CT, real_CT) + criterion_identity(iden_MRI, real_MRI)
                    else:
                        loss_iden = 0.0


                    # discriminator make predictions

                    pred_fake_MRI = D_MRI(fake_MRI)
                    pred_fake_CT = D_CT(fake_CT)

                    valid_label_CT = torch.ones_like(pred_fake_CT, device=device)
                    valid_label_MRI = torch.ones_like(pred_fake_MRI, device=device)

                    # generator losses

                    loss_GAN_CT = criterion_GAN(pred_fake_MRI, valid_label_MRI)
                    loss_GAN_MRI = criterion_GAN(pred_fake_CT, valid_label_CT)
                    loss_cycle_CT = criterion_cycle(rec_CT, real_CT)
                    loss_cycle_MRI = criterion_cycle(rec_MRI, real_MRI)
                    loss_G = loss_GAN_CT + loss_GAN_MRI + lambda_cycle * (loss_cycle_CT + loss_cycle_MRI) + lambda_identity * loss_iden
                
                # scale and backward pass
                if loss_G is not None:
                    scaler_G.scale(loss_G).backward()
                    scaler_G.step(optimizer_G)
                    scaler_G.update()

            # without amp
            else:
                fake_MRI = G(real_CT)
                fake_CT = F(real_MRI)
                rec_CT = F(fake_MRI)  
                rec_MRI = G(fake_CT)
                    

                #identity loss (if using)
                if identity_loss:
                    iden_CT = F(real_CT)
                    iden_MRI = G(real_MRI)
                    loss_iden = criterion_identity(iden_CT, real_CT) + criterion_identity(iden_MRI, real_MRI)
                else:
                    loss_iden = 0.0

                # discriminator make predictions
            
                pred_fake_MRI = D_MRI(fake_MRI)
                pred_fake_CT = D_CT(fake_CT)
               
                valid_label_CT = torch.ones_like(pred_fake_CT, device=device)                 
                valid_label_MRI = torch.ones_like(pred_fake_MRI, device=device)
                

                # generator losses
                
                loss_GAN_CT = criterion_GAN(pred_fake_MRI, valid_label_MRI)
                loss_GAN_MRI = criterion_GAN(pred_fake_CT, valid_label_CT)
                loss_cycle_CT = criterion_cycle(rec_CT, real_CT)
                loss_cycle_MRI = criterion_cycle(rec_MRI, real_MRI)
                loss_G = loss_GAN_CT + loss_GAN_MRI + lambda_cycle * (loss_cycle_CT + loss_cycle_MRI) + lambda_identity * loss_iden


                loss_G.backward()
                optimizer_G.step()


                # Train Discriminators
                # Train D_CT
		
            optimizer_D_CT.zero_grad()
            if use_amp:
                with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):

                    pred_real_CT = D_CT(real_CT)
                    pred_fake_CT_detached = D_CT(fake_CT.detach())
                    loss_D_CT = 0.5 * (criterion_GAN(pred_real_CT, torch.ones_like(pred_real_CT))+ criterion_GAN(pred_fake_CT_detached,torch.zeros_like(pred_fake_CT_detached)))

                if loss_D_CT is not None:
                    scaler_D.scale(loss_D_CT).backward()
                    scaler_D.step(optimizer_D_CT)
                    scaler_D.update()
            else:
                pred_real_CT = D_CT(real_CT)
                pred_fake_CT_detached = D_CT(fake_CT.detach())
                loss_D_CT = 0.5 * (criterion_GAN(pred_real_CT, torch.ones_like(pred_real_CT))+ criterion_GAN(pred_fake_CT_detached,torch.zeros_like(pred_fake_CT_detached)))

                loss_D_CT.backward()
                optimizer_D_CT.step()
                   
             
 
                # Train D_MRI
  
            optimizer_D_MRI.zero_grad()
            if use_amp:
                with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
 
                    pred_real_MRI = D_MRI(real_MRI)
                    pred_fake_MRI_detached = D_MRI(fake_MRI.detach())
                    loss_D_MRI = 0.5 * (criterion_GAN(pred_real_MRI, torch.ones_like(pred_real_MRI))+ criterion_GAN(pred_fake_MRI_detached, torch.zeros_like(pred_fake_MRI_detached)))

                if loss_D_MRI is not None:
                    scaler_D.scale(loss_D_MRI).backward()
                    scaler_D.step(optimizer_D_MRI)
                    scaler_D.update()
            else:
                pred_real_MRI = D_MRI(real_MRI)
                pred_fake_MRI_detached = D_MRI(fake_MRI.detach())
                loss_D_MRI = 0.5 * (criterion_GAN(pred_real_MRI, torch.ones_like(pred_real_MRI))+ criterion_GAN(pred_fake_MRI_detached, torch.zeros_like(pred_fake_MRI_detached)))

 
                loss_D_MRI.backward()
                optimizer_D_MRI.step()
            
            # accumulate losses
            if loss_G is not None:
                running_loss_G += loss_G.item()
            if loss_D_CT is not None:
                running_loss_D_CT += loss_D_CT.item()
            
            if loss_D_MRI is not None:
                running_loss_D_MRI += loss_D_MRI.item()

            if identity_loss and loss_iden is not None: 
                running_loss_iden += loss_iden.item()

            # call log_loss function from utils
            log_loss(epoch, running_loss_G, running_loss_D_CT, running_loss_D_MRI, num_batches = num_batches, writer=writer, loss_iden = running_loss_iden if identity_loss else None)


        # generate and save 4 images of each fake and rec every 10 epochs
        if (epoch +1 )% 10 ==0 and vis_real_CT is not None and vis_real_MRI is not None:

           with torch.no_grad():
               fake_MRI = G(vis_real_CT)
               rec_MRI = F(fake_MRI)
               fake_CT = F(vis_real_MRI)
               rec_MRI = G(fake_CT)

           for g in range(vis_real_CT.shape[0]):		
               save_images(
                   real_CT = vis_real_CT[g],
                   fake_MRI = fake_MRI[g],
                   rec_CT = rec_CT[g],
                   real_MRI = vis_real_MRI[g],
                   fake_CT = fake_CT[g],
                   rec_MRI = rec_MRI[g],
                   image_dir = image_dir,
                   filename=f"cycle_epoch_{epoch+1:03d}.png"
               )
         
        save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            epoch=epoch,
            G=G,
            F=F,
            D_CT=D_CT,
            D_MRI = D_MRI,
            optimizer_G=optimizer_G,
            optimizer_D_CT=optimizer_D_CT,
            optimizer_D_MRI=optimizer_D_MRI,
            scaler_G=scaler_G,
            scaler_D=scaler_D,
            val_loss_G=running_loss_G/max(1,num_batches),
            is_latest=True
        )

    print("Training complete.")

if __name__ == "__main__":

    train()
