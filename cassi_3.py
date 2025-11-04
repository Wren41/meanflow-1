import os
import argparse
import json
import numpy as np
import math
from tqdm import tqdm
from PIL import Image
import scipy.io as sio
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt 
import torch
import torch.distributed as dist
from diffusers.models import AutoencoderKL

import torch_fidelity
from skimage.metrics import structural_similarity , peak_signal_noise_ratio
from guided_diffusion.measurements import get_noise,get_operator

from MeanFlow.sit import SiT_models
from MeanFlow.meanflow_sampler import meanflow_sampler
from util.img_utils import clear_color

def save_gt_img(gt,path):
    row = 1
    col = 3
    figure,ax = plt.subplots(row,col,figsize=(col,row))
    if row == 1:
        for j in range(col):
            ax[j].imshow(gt[:,:,j],cmap='gray')
            ax[j].axis('off')
            ax[j].set_title(f'GT_{j}')
    else:
        for i in range(row):
            for j in range(col):
                ax[i,j].imshow(gt[i*col+j],cmap='gray')
                ax[i,j].axis('off')
                ax[i,j].set_title(f'GT_{i*col+j}')
    plt.tight_layout()
    plt.savefig(path,dpi=300, bbox_inches='tight')
    plt.close(figure)   

def load_yaml(file_path:str)->dict:
    with open(file_path) as f:
        config = yaml.load(f,Loader=yaml.FullLoader)
    return config

def main(args):
    """
    Run sampling and evaluation.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU"
    # torch.set_grad_enabled(False)

    # Setup DDP:

    if args.distributed and torch.cuda.device_count() > 1:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        device = rank % torch.cuda.device_count()
        world_size = dist.get_world_size()
        seed = args.global_seed * world_size + rank
        torch.manual_seed(seed)
        torch.cuda.set_device(device)
        print(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")
    else:
        rank = 0
        device = 0
        world_size = 1
        seed = args.global_seed * world_size + rank
        torch.manual_seed(seed)
        torch.cuda.set_device(device)
        print(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")

    # Load model:
    block_kwargs = {"fused_attn": False, "qk_norm": False}
    latent_size = args.resolution // 8
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        use_cfg = True,
        **block_kwargs,
    ).to(device)
    
    # Load checkpoint
    # state_dict = torch.load(args.ckpt, map_location=f'cuda:{device}')['ema']
    state_dict = torch.load(args.ckpt, map_location=f'cuda:{device}')
    model.load_state_dict(state_dict)
    model.eval()
    # vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
    local_vae_path = '/home/hnu/E/CASSI/DMPlug-main/sd-vae-ft-mse'
    vae = AutoencoderKL.from_pretrained(local_vae_path).to(device)
    vae.eval()
    assert args.cfg_scale >= 1.0, "In almost all cases, cfg_scale should be >= 1.0"

    # Create folder to save samples:
    # model_string_name = args.model.replace("/", "-")
    # ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
    # folder_name = f"meanflow-{model_string_name}-{ckpt_string_name}-size-{args.resolution}-" \
    #               f"cfg-{args.cfg_scale}-steps-{args.num_steps}-seed-{args.global_seed}"
    folder_name = f'KAIST_simulation'
    eval_fid_dir = f"{args.sample_dir}/{folder_name}"
    img_folder = eval_fid_dir+'/scene01'
    if rank == 0:
        os.makedirs(eval_fid_dir, exist_ok=True)            # saving FID results.
        os.makedirs(img_folder, exist_ok=True)              # saving images
        print(f"Saving .png samples at {img_folder}")
     # 只在分布式环境中调用barrier
    # if args.distributed and torch.cuda.device_count() > 1:
    #     dist.barrier()
    n = args.per_proc_batch_size 
    # global_batch_size = n * dist.get_world_size()
    # 导入数据
    dtype = torch.float32
    gt_img_path = '/home/hnu/E/CASSI/DMPlug-main/data/KAIST_simulation/Testing_data/scene01.mat'
    gt_img = sio.loadmat(gt_img_path)['img']   #(2704,3376,28) KAIST2021是HSI
    print(f'max:{np.max(gt_img)},min:{np.min(gt_img)}')
    gt_img[gt_img<0] = 0
    gt_img[gt_img>1] = 1
    gt_img = gt_img.astype(np.float32)
    # 先测试前3个通道杯子的坐标h:（260，1000）w:（320，960）
    # gt_img = gt_img[1704:2344,320:960,:3]
    gt_img = gt_img[:,:,:3]
    ref_numpy = gt_img
    save_gt_img(ref_numpy, f"{img_folder}/gt.png")
    ref_img = np.transpose(ref_numpy,(2,0,1))
    ref_img = torch.Tensor(ref_img).unsqueeze(0).to(device).to(dtype)
    ref_img.requires_grad_(False)
    # print(ref_img.shape,ref_numpy.shape)
    nc,ms = ref_img.shape[1],ref_img.shape[2]
    # 准备算子和噪声
    task ='simu_cassi'
    task_config = 'configs/tasks/{}_config.yaml'.format(task)
    task_config = load_yaml(task_config)
    measure_config = task_config['measurement']
    operator = get_operator(device=device,**measure_config['operator'])
    noiser = get_noise(**measure_config['noise'])
    # 生成掩码
    mask_path = '/home/hnu/E/CASSI/DMPlug-main/data/KAIST_simulation/mask.mat'
    mask = sio.loadmat(mask_path)['mask']
    mask3d = np.tile(mask[:,:,np.newaxis,np.newaxis],(1,1,nc,1))
    mask3d = np.transpose(mask3d,(3,2,0,1))
    mask3d = torch.from_numpy(mask3d).to(device).to(dtype)
    # mask3d_shift = operator.shift(mask3d)
    
    # 生成测量数据,y=A(x)+n
    y = operator.forward(ref_img, mask3d)
    y_n = noiser(y)
    y_n.requires_grad_(False)
    hight,wid = y_n.shape[2],y_n.shape[3]
    plt.figure(figsize=(2,2))
    plt.title(f'{hight}*{wid}')
    plt.axis('off')
    plt.imshow(clear_color(y_n),cmap='gray')
    plt.savefig(os.path.join(img_folder,'y.png'),dpi=300,bbox_inches='tight')
    # 冻结model和vae的参数
    for param in model.parameters():
        param.requires_grad = False
    for param in vae.parameters():
        param.requires_grad = False
    assert all(not param.requires_grad for param in model.parameters()), "model参数未冻结"
    assert all(not param.requires_grad for param in vae.parameters()), "vae参数未冻结"
    # 检验是否冻结成功
    print(f'模型参数是否冻结: {all(not param.requires_grad for param in model.parameters())}')
    print(f'vae参数是否冻结: {all(not param.requires_grad for param in vae.parameters())}')
    # 生成初始点，损失函数和优化器
    Z = torch.randn((1,model.in_channels,latent_size,latent_size),device=device,dtype=dtype,requires_grad=True)
    params_group = {'params':Z,'lr':0.01}
    optimizer = torch.optim.Adam([params_group])
    scheduler = StepLR(optimizer, step_size=2000, gamma=0.9)
    criterion = torch.nn.MSELoss().to(device)
    global_batch_size = n * world_size #1
    iterations = 25000
    if rank == 0:
        print(f"Total number of iterations that will be performed: {iterations}")
        print(f"SiT Parameters: {sum(p.numel()/1e6 for p in model.parameters()):,} M")
        print(f"Using {args.num_steps}-step sampling")
    
    samples_needed_this_gpu = int(iterations // world_size)
    assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
    # 训练迭代
    psnrs = []
    ssims = []
    losses = []
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    out_row = 1
    out_col = 3
    for iterator in pbar:
        optimizer.zero_grad()
        # z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        # print(z.shape)
        # y = torch.randint(0, args.num_classes, (n,), device=device) #(1,28,256,256)
            # Sample images using MeanFlow:
        samples = meanflow_sampler(
                model=model, 
                latents=Z,
                # y=y,
                cfg_scale=args.cfg_scale,
                num_steps=args.num_steps,
            ).to(torch.float32)
        latents_scale = torch.tensor(
            [0.18125, 0.18125, 0.18125, 0.18125]
            ).view(1, 4, 1, 1).to(device)
        latents_bias = torch.tensor(
            [0., 0., 0., 0.]
            ).view(1, 4, 1, 1).to(device)
        samples = vae.decode((samples -  latents_bias) / latents_scale).sample
        samples = (samples + 1) / 2.  # 归一化到[0,1]
        output = samples
        # 保存结果
        temp_fig,axes = plt.subplots(out_row,out_col,figsize=(out_col,out_row))
        temp_out = output.detach().cpu().numpy().squeeze()
        if out_row == 1:
            for j in range(out_col):
                axes[j].imshow(temp_out[j,:,:],cmap='gray')
                axes[j].axis('off')
                axes[j].set_title(f"band {j}")
        else:
            for i in range(out_row):
                for j in range(out_col):
                    axes[i,j].imshow(temp_out[i*out_col+j,:,:])
                    axes[i,j].axis('off')
                    axes[i,j].set_title(f"band {i*out_col+j}")
        plt.tight_layout()
        plt.savefig(os.path.join(img_folder,f'temp.png'),dpi=300, bbox_inches='tight')
        plt.close()
        # if iterator % 5000 == 0:
        #     iter_fig,iter_axes = plt.subplots(out_row,out_col,figsize=(out_col,out_row))
        #     if out_row == 1:
        #         for j in range(out_col):
        #             iter_axes[j].imshow(temp_out[j,:,:],cmap='gray')
        #             iter_axes[j].axis('off')
        #             iter_axes[j].set_title(f"band {j}")
        #     else:
        #         for i in range(out_row):
        #             for j in range(out_col):
        #                 iter_axes[i,j].imshow(temp_out[i*out_col+j,:,:])
        #                 iter_axes[i,j].axis('off')
        #                 iter_axes[i,j].set_title(f"band {i*out_col+j}")    
        #     plt.tight_layout()
        #     plt.savefig(os.path.join(img_folder,f'temp_{iterator}.png'),dpi=300, bbox_inches='tight')
        #     plt.close(iter_fig)
        y_hat_n = operator.forward(output, mask3d) 
        # 保存y_hat_n
        h = y_hat_n.shape[2]
        w = y_hat_n.shape[3]
        temp_yn = y_hat_n.detach().cpu().numpy().squeeze()
        plt.figure(figsize=(2,2))
        plt.title(f'{h}*{w}')
        plt.axis('off')
        plt.imshow(temp_yn,cmap='gray')
        plt.savefig(os.path.join(img_folder,'y_hat_n.png'),dpi=300,bbox_inches='tight')
        plt.close()
        loss = criterion(y_hat_n, y_n)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

        pbar.set_postfix({
            'loss':f'{loss.item():.6f}',
            'epoch':f'{iterator}/{iterations}'
        })

        with torch.no_grad():
            output_numpy = output.detach().cpu().numpy().squeeze()
            output_numpy = np.transpose(output_numpy,(1,2,0))
            # 计算psnr
            tmp_psnr = peak_signal_noise_ratio(ref_numpy,output_numpy)
            psnrs.append(tmp_psnr)
            # 计算ssim
            tmp_ssim = structural_similarity(ref_numpy,output_numpy,channel_axis=2,data_range=1)
            ssims.append(tmp_ssim)
            if iterator % 500 == 0:
                print(f"PSNR: {tmp_psnr:.4f}, SSIM: {tmp_ssim:.4f}")    
            if len(psnrs) == 1 or (len(psnrs)>1 and tmp_psnr > np.max(psnrs[:-1])):
                # 保存最好的结果
                best_img = output_numpy
            fig,axes = plt.subplots(out_row,out_col,figsize=(out_col,out_row))
            if out_row == 1:
                for j in range(out_col):
                    axes[j].imshow(best_img[:,:,j],cmap='gray')
                    axes[j].axis('off')
                    axes[j].set_title(f"band {j}")
            else:
                for i in range(out_row):
                    for j in range(out_col):
                        axes[i,j].imshow(best_img[:,:,i*out_col+j],cmap='gray')
                        axes[i,j].axis('off')
                        axes[i,j].set_title(f"band {i*out_col+j}")
            plt.tight_layout()
            plt.savefig(os.path.join(img_folder,'best.png'),dpi=300, bbox_inches='tight')
            plt.close()

    plt.figure()
    plt.plot(np.array(losses))
    plt.savefig(os.path.join(img_folder, 'loss.png'))
    plt.close()

    plt.figure()
    plt.plot(np.array(psnrs))
    plt.title('Max PSNR: {}'.format(np.max(np.array(psnrs))))
    plt.savefig(os.path.join(img_folder, 'psnr.png'),dpi=300, bbox_inches='tight')
    plt.close()

    psnr_res= np.max(np.array(psnrs))
    ssim_res = np.max(np.array(ssims))
    loss_res = np.min(np.array(losses))
    print(f"PSNR: {psnr_res:.4f}, SSIM: {ssim_res:.4f}, Loss: {loss_res:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # seed
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--distributed", action="store_true", help="Enable distributed sampling")
    
    # logging/saving:
    # parser.add_argument("--ckpt", type=str, required=True, help="Path to a MeanFlow checkpoint.")
    # 修改为
    parser.add_argument("--ckpt", type=str, default="/home/hnu/E/CASSI/DMPlug-main/models/sit_xl_2_meanflow_ema.pt", help="Path to a MeanFlow checkpoint.")
    
    parser.add_argument("--sample-dir", type=str, default="samples")

    # model
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)

    # sampling
    parser.add_argument("--per-proc-batch-size", type=int, default=1)
    parser.add_argument("--num-fid-samples", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=1, help="Number of sampling steps")
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    
    # Evaluation metrics
    parser.add_argument("--compute-metrics", action="store_true", help="Compute FID and IS after sampling")
    parser.add_argument("--fid-statistics-file", type=str, default="", 
                       help="Path to pre-computed FID statistics file")

    args = parser.parse_args()
    
    main(args)