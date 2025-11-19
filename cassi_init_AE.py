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
from torch.optim.lr_scheduler import StepLR
import torch.nn as nn
from initial_predictor.DAUHST import DAUHST
from MST import MST
from sklearn.decomposition import NMF

def estimate_spectral_biasis(HSI,T=200):
    device = HSI.device
    print(HSI.shape)
    A = HSI[:,[13, 20, 27],:,:]
    print(A.shape)
    A = A.reshape(1,3,-1)
    print(A.shape)
    E = torch.randn(1,28,3,requires_grad=True,device=device)
    optimizer = torch.optim.Adam([E], lr=0.01)
    path = '/home/hnu/E/CASSI/DMPlug-main/AE.png'
    for t in range(T):
        optimizer.zero_grad()
        recon = torch.matmul(E,A).reshape(1,28,256,256)
        ref_numpy = recon.squeeze().permute(1,2,0).detach().cpu().numpy()
        save_img(ref_numpy,path)
        loss = torch.mean((recon - HSI)**2)
        loss.backward()
        optimizer.step()
        if t%10==0:
            print(f'iter {t}: loss={loss.item()}')
    return E



def save_E(E,img_folder):
    E = E.detach().cpu().numpy().squeeze()
    # (28,3)
    plt.figure(figsize=(2,2))
    plt.title(f'{E.shape[0]}*{E.shape[1]}')
    plt.axis('off')
    plt.imshow(E)
    plt.savefig(os.path.join(img_folder,f'E.png'),dpi=300)
    plt.close()  

def init_shift_mask(mask_path,device):
    mask = sio.loadmat(mask_path)['mask_3d_shift']
    mask = np.transpose(mask,(2,0,1))
    mask = torch.from_numpy(mask)
    Phi_batch = mask.unsqueeze(0)
    Phi_s_batch = torch.sum(Phi_batch**2,1)
    Phi_s_batch[Phi_s_batch==0]=1
    Phi_batch = Phi_batch.to(device)
    Phi_s_batch = Phi_s_batch.to(device)
    return Phi_batch,Phi_s_batch


def save_img(gt,path,name='ch'):
    row = 4
    col =7
    figure,ax = plt.subplots(row,col,figsize=(col,row))
    for i in range(row):
        for j in range(col):
            ax[i,j].imshow(gt[:,:,i*col+j],cmap='gray')
            ax[i,j].axis('off')
            ax[i,j].set_title(f'{name}_{i*col+j}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close(figure) 

def save_mes(data,path,name='y'):
    hight,wid = data.shape[2],data.shape[3]
    data = data.detach().cpu().numpy().squeeze()
    plt.figure(figsize=(2,2))
    plt.title(f'{hight}*{wid}')
    plt.axis('off')
    plt.imshow(data)
    plt.savefig(os.path.join(path,f'{name}.png'),dpi=300)
    plt.close()  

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
    local_vae_path = '/home/hnu/E/CASSI/DMPlug-main/sd-vae-ft-mse'
    vae = AutoencoderKL.from_pretrained(local_vae_path).to(device)
    vae.eval()
    assert args.cfg_scale >= 1.0, "In almost all cases, cfg_scale should be >= 1.0"

    # Create folder to save samples:
    # model_string_name = args.model.replace("/", "-")
    # ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
    # folder_name = f"meanflow-{model_string_name}-{ckpt_string_name}-size-{args.resolution}-" \
    #               f"cfg-{args.cfg_scale}-steps-{args.num_steps}-seed-{args.global_seed}"
    folder_name = f'KAIST_simulation_init_AE'
    eval_fid_dir = f"{args.sample_dir}/{folder_name}"
    img_folder = eval_fid_dir+'/scene01'
    if rank == 0:
        os.makedirs(eval_fid_dir, exist_ok=True)            # saving FID results.
        os.makedirs(img_folder, exist_ok=True)              # saving images
        print(f"Saving .png samples at {eval_fid_dir}")
     # 只在分布式环境中调用barrier
    # if args.distributed and torch.cuda.device_count() > 1:
    #     dist.barrier()
    n = args.per_proc_batch_size 
    # global_batch_size = n * dist.get_world_size()
    # 导入数据
    dtype = torch.float32
    gt_img_path = '/home/hnu/E/CASSI/DMPlug-main/data/KAIST_simulation/Testing_data/scene01.mat'
    gt_img = sio.loadmat(gt_img_path)['img']   #(h,w,28)
    gt_img[gt_img<0] = 0
    gt_img[gt_img>1] = 1
    gt_img = gt_img.astype(np.float32)
    # 先测试前28个通道
    ref_numpy = gt_img
    save_img(ref_numpy, f"{img_folder}/gt.png")
    ref_img = np.transpose(ref_numpy,(2,0,1))
    ref_img = torch.Tensor(ref_img).unsqueeze(0).to(device).to(dtype)   #（1，B，H，W） 
    print(ref_img.shape)
    ref_img.requires_grad_(False)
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

    # 生成测量数据,y=A(x)+n
    y = operator.forward(ref_img, mask3d)
    y_n = noiser(y)
    y_n.requires_grad_(False)
    save_mes(y_n,img_folder,name='y')

    # 冻结model和vae的参数
    for param in model.parameters():
        param.requires_grad = False
    for param in vae.parameters():
        param.requires_grad = False
    assert all(not param.requires_grad for param in model.parameters()), "model参数未冻结"
    assert all(not param.requires_grad for param in vae.parameters()), "vae参数未冻结"
    # 检验meanflow是否冻结成功
    print(f'模型参数是否冻结: {all(not param.requires_grad for param in model.parameters())}')
    print(f'vae参数是否冻结: {all(not param.requires_grad for param in vae.parameters())}')
    global_batch_size = n * world_size #1
    iterations = 1500
    if rank == 0:
        print(f"Total number of iterations that will be performed: {iterations}")
        print(f"SiT Parameters: {sum(p.numel()/1e6 for p in model.parameters()):,} M")
        print(f"Using {args.num_steps}-step sampling")
    
    samples_needed_this_gpu = int(iterations // world_size)
    assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
    # 初始化预测值,选择的模型需要偏移的mask
    initial_predictor = DAUHST(num_iterations=3).to(device)
    initial_predictor_ckpt = '/home/hnu/E/CASSI/DMPlug-main/initial_predictor/dauhst_3stg.pth'
    initial_predictor_sate_dict= torch.load(initial_predictor_ckpt)
    initial_predictor.load_state_dict({k.replace('module.',''):v for k,v in initial_predictor_sate_dict.items()},
                                      strict=True)
    initial_predictor.eval()
    shift_mask_path = '/home/hnu/E/CASSI/DMPlug-main/data/TSA_simu_data/mask_3d_shift.mat'
    inputmask_for_init= init_shift_mask(shift_mask_path,device)
    meas_for_init = y_n.squeeze(1).to(device)
    with torch.no_grad():
        initial_predictor_output = initial_predictor(meas_for_init,inputmask_for_init)  #(1,28,256,256)
    init_pred = np.transpose(initial_predictor_output.detach().cpu().numpy(),(0,2,3,1)).squeeze()

    init_psnr = peak_signal_noise_ratio(ref_numpy,init_pred)
    init_ssim = structural_similarity(ref_numpy,init_pred,channel_axis=2,data_range=1)
    print(f'初始预测值PSNR: {init_psnr:.4f},初始预测值SSIM: {init_ssim:.4f}')
    save_img(init_pred, f"{img_folder}/init_pred.png")
    # 训练迭代
    E = estimate_spectral_biasis(initial_predictor_output)
    E.requires_grad_(False)
    Z = torch.randn((1,model.in_channels,latent_size,latent_size),device=device,dtype=dtype,requires_grad=True)
    # 优化器更新E参数和Z
    # params_group = [{'params':estimator.parameters(),'lr':1e-3},
    #                 {'params':Z,'lr':0.01}]
    params_group = [{'params':Z,'lr':0.01}]
    optimizer = torch.optim.Adam(params_group)
    criterion = torch.nn.MSELoss().to(device)
    criterion2 = torch.nn.MSELoss().to(device)
    psnrs = []
    ssims = []
    losses = []
    scale = 0.01
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    for iterator in pbar:
        optimizer.zero_grad()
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
        
        # 通过VAE解码器并归一化
        samples = vae.decode((samples - latents_bias) / latents_scale).sample
        samples = (samples + 1) / 2.  # 归一化到[0,1]
        
        output = torch.matmul(E,samples.reshape(1,3,-1)).reshape(1,nc,ms,ms)


        # 计算E_estimator的输出
        # E_est = e_estimator(E)
        # # print(E_est.shape)
        # save_E(E_est,img_folder)
        # 输出
        # output = torch.matmul(E,A.reshape(1,3,-1)).reshape(1,nc,ms,ms)
        ae_output = output.detach().cpu().numpy().squeeze()
        ae_output = np.transpose(ae_output,(1,2,0))
        save_img(ae_output,os.path.join(img_folder,'adjust_output.png'),name='t')

        
        # 更新输出
        # Ax = operator.forward(output,mask3d)
        # difference = y_n - Ax
        # norm = torch.linalg.norm(difference)
        # norm_grad = torch.autograd.grad(outputs=norm, inputs=output)[0]
        # output = output - scale * norm_grad 
        # temp_out = output.detach().cpu().numpy().squeeze()
        # temp_out = np.transpose(temp_out,(1,2,0))
        # save_img(temp_out,os.path.join(img_folder,'DPS_output.png'),name='t')
        # 计算loss
        y_hat_n = operator.forward(output, mask3d)
        save_mes(y_hat_n,img_folder,name='y_hat')
        loss = torch.sqrt(criterion(y_hat_n, y_n))
        print(f'iter:{iterator},loss:{loss.item():.6f}')
        # 执行loss的反向传播
        loss.backward() 
        
        optimizer.step()
        losses.append(loss.item())
        

        pbar.set_postfix({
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

            if len(psnrs) == 1 or (len(psnrs)>1 and tmp_psnr > np.max(psnrs[:-1])):
                # 保存最好的结果
                best_img = output_numpy
                save_img(best_img,os.path.join(img_folder,'best.png'),name='best')
                print(f'iter:{iterator},PSNR:{tmp_psnr:.6f},SSIM:{tmp_ssim:.6f}')

    plt.plot(np.array(losses),label='loss')
    plt.legend()
    plt.title('Min Loss: {:.6f}'.format(np.min(np.array(losses))))
    plt.savefig(os.path.join(img_folder, 'loss.png'))
    plt.close()

    plt.plot(np.array(psnrs),label='psnr')
    plt.title('Max PSNR: {:.6f}'.format(np.max(np.array(psnrs))))
    plt.savefig(os.path.join(img_folder, 'psnr.png'),dpi=300, bbox_inches='tight')
    plt.close()

    psnr_res= np.max(np.array(psnrs))
    ssim_res = np.max(np.array(ssims))
    loss_res = np.min(np.array(losses))
    print(f"PSNR: {psnr_res:.6f}, SSIM: {ssim_res:.6f}, Loss: {loss_res:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # seed
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--distributed", action="store_true", help="Enable distributed sampling")
    
    # logging/saving:
    # parser.add_argument("--ckpt", type=str, required=True, help="Path to a MeanFlow checkpoint.")
    # 修改为
    parser.add_argument("--ckpt", type=str, default="/home/hnu/E/CASSI/DMPlug-main/models/sit_xl_2_meanflow_ema.pt", help="Path to a MeanFlow checkpoint.")
    
    parser.add_argument("--sample-dir", type=str, default="results")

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