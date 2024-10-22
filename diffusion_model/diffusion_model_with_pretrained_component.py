from diffusers import StableDiffusionXLControlNetXSPipeline, StableDiffusionXLPipeline
from diffusers.models import UNet2DConditionModel
# load control net
import torch
import os 
from accelerate import Accelerator
from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
#triton
import platform
system_name = platform.system()
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel
import wandb
# device = 'mps' if system_name == 'Darwin' else 'cuda'


model_name = "stabilityai/stable-diffusion-xl-base-1.0"
clip_name = "zueskalare/clip-vit-large-patch14-TrainForMeta"
# clip_name = "openai/clip-vit-large-patch14"


acceleate_config = {
    "gradient_accumulation_steps": 10,
    "mixed_precision": 'fp16',
    "report_to": "wandb",
    "project_config": {
        "project": "diffusion",
        "project_dir":"diffusion_project",
        "logging_dir": "diffusion_project/logs",
    }
}
accelerator = Accelerator(
    gradient_accumulation_steps=acceleate_config["gradient_accumulation_steps"],
    mixed_precision=acceleate_config["mixed_precision"],
    log_with=acceleate_config["report_to"],
    project_config=ProjectConfiguration(acceleate_config["project_config"]),
    # log_with='wandb'
)

accelerator.init_trackers(project_name="diffusion_project",config=acceleate_config)
dtype = torch.float16
weight_type = torch.float16

device = accelerator.device



from diffusers import schedulers
from diffusers.models import UNet2DConditionModel,AutoencoderKL
import torch        
from datasets import load_dataset, load_from_disk
from transformers import CLIPTextModel, CLIPTokenizerFast,CLIPTokenizer,CLIPTextModelWithProjection
clip_text_model = CLIPTextModel.from_pretrained(clip_name)
clip_tokenizer = CLIPTokenizerFast.from_pretrained(clip_name)

vae_mdoel = AutoencoderKL.from_pretrained(model_name,subfolder="vae")
unet_model = UNet2DConditionModel.from_pretrained(model_name,subfolder="unet")
tokenizer2 = CLIPTokenizer.from_pretrained(model_name,subfolder="tokenizer_2")
text_model2 = CLIPTextModelWithProjection.from_pretrained(model_name,subfolder="text_encoder_2")
scheduler = schedulers.EulerDiscreteScheduler.from_pretrained(model_name,subfolder="scheduler")

stable_diffusion_pipeline = StableDiffusionXLPipeline(
    vae=vae_mdoel,
    unet=unet_model,
    text_encoder=clip_text_model,
    tokenizer=clip_tokenizer,
    scheduler=scheduler,
    tokenizer_2=tokenizer2,
    text_encoder_2=text_model2,
).to(device)


model_name = f"zueskalare/metamaterial_sdxl_{clip_name.split('/')[1]}-2"
print('Pushing to hub')
if accelerator.is_main_process:
    stable_diffusion_pipeline.push_to_hub(model_name)
accelerator.wait_for_everyone()

diffusiondb = load_dataset(path="zueskalare/meta_pattern",split="train")   
# diffusiondb = diffusiondb.select(range(100))
print(diffusiondb)


from torchvision.transforms import v2 as transforms
import random 
def augementation(batch,augenment= 5):
    keys = list(batch.keys())
    res = {dict_key:[] for dict_key in keys}
    # print(res)
    image_transform = transforms.Compose([
    
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomResizedCrop(1024,scale=(0.5,1.0),ratio=(1.0,1.0)),
    ])
    for i in range(len(batch[keys[0]])):
        input_image = batch["input_image"][i]
        image = batch["image"][i]
        prompt = batch["prompt"][i]
        SDPrompt = batch["SDPrompt"][i]
        
        
        
        for j in range(augenment):
            # random shuffle SDPromptlist
            # random drop 1-3 phrases
            SDPrompt_list = SDPrompt.split(",")
            SDPrompt_list[0] = ' ' + SDPrompt_list[0]
            
            random.shuffle(SDPrompt_list)
            drop_num = random.randint(1,3)
            SDPrompt_list = SDPrompt_list[drop_num:]
            SDPrompt_re = ','.join(SDPrompt_list).strip()
            image_re = image_transform(image)
            
            res["input_image"].append(input_image)
            res["image"].append(image_re)
            res["prompt"].append(prompt)
            res["SDPrompt"].append(SDPrompt_re)
        # print(res)
            
    return res
            
            
            
    
diffusiondb = diffusiondb.map(augementation,batched=True,batch_size=10)


if accelerator.is_main_process:
    stable_diffusion_pipeline.push_to_hub(model_name)


# info about dataset
image_colunm = "image" 
text_column = "SDPrompt"

# shuffle the data
import time
seed = int(time.time())
diffusiondb = diffusiondb.shuffle(seed=seed)

from diffusers.models import AutoencoderKL,UNet2DConditionModel
vae = AutoencoderKL.from_pretrained(model_name,subfolder='vae',torch_type=torch.float32).to(device)                                    # use float32 to avoid Nan loss
unet = UNet2DConditionModel.from_pretrained(model_name,subfolder='unet').to(device)
# # unet is for train 
# unet.train();

# important information
print("vae_input_shape",vae.config.sample_size,
      # "unet_input_shape",unet.config.sample_size
      )

print(vae.config.latent_channels)


import torch.utils
from torchvision import transforms


def compute_time_ids(original_size, crops_coords_top_left,  weight_dtype,resolution=1024,device=device):
    # print(original_size, crops_coords_top_left)
    # Adapted from pipeline.StableDiffusionXLPipeline._get_add_time_ids
    target_size = (resolution, resolution)
    add_time_ids = list(original_size + crops_coords_top_left + target_size)
    add_time_ids = torch.tensor([add_time_ids])
    add_time_ids = add_time_ids.to(device, dtype=weight_dtype)
    return add_time_ids


def encode_promt(pipeline,data,data_col='text'):
    with torch.no_grad():
        res = pipeline.encode_prompt(data[data_col],device=device)
        prompt_embeds,negative_prompt_embeds,pooled_embeds,negative_pooled_embeds = res
    return {'prompt_embeds':prompt_embeds.to('cpu'),'pooled_embeds':pooled_embeds.to('cpu')}


import random 
from torchvision.transforms.functional import crop
resolution = vae.config.sample_size
train_resize = transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR)
train_crop = transforms.RandomCrop(resolution)
train_flip = transforms.RandomHorizontalFlip(p=1.0)
train_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
# with transform
def preprocess_train(examples,image_col='image',resolution=1024):
    # print(examples)
    images = [image.convert("RGB") for image in examples[image_col]]
    # image aug
    original_sizes = []
    all_images = []
    crop_top_lefts = []
    for image in images:
        original_sizes.append((image.height, image.width))
        image = train_resize(image)
        if random.random() < 0.5:
            # flip
            image = train_flip(image)
        # random crop
        y1, x1, h, w = train_crop.get_params(image, (resolution, resolution))
        image = crop(image, y1, x1, h, w)
        crop_top_left = (y1, x1)
        crop_top_lefts.append(crop_top_left)
        image = train_transforms(image)
        all_images.append(image)

    examples["original_sizes"] = original_sizes
    examples["crop_top_lefts"] = crop_top_lefts
    examples["pixel_values"] = all_images
    return examples


# with transform 
def compute_vae_encodings(vae,batch):
    # print(batch)
    images = batch["pixel_values"]
    pixel_values = torch.stack(list(images))
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    pixel_values = pixel_values.to(vae.device, dtype=vae.dtype)

    with torch.no_grad():
        model_input = vae.encode(pixel_values).latent_dist.sample()
    model_input = model_input * vae.config.scaling_factor
    # print(pixel_values, model_input)
    return {"model_input": model_input}
    

# start do the preprocessing
import functools
encode_prompt_fn = functools.partial(encode_promt,stable_diffusion_pipeline,data_col=text_column);
text_embedding_data = diffusiondb.map(encode_prompt_fn,batched=True,batch_size=8)

# clean 
del encode_prompt_fn,stable_diffusion_pipeline


image_encode_data = diffusiondb.with_transform(functools.partial(preprocess_train,image_col=image_colunm,resolution=resolution))
image_encode_fn = functools.partial(compute_vae_encodings,vae)
image_encode_data = image_encode_data.map(image_encode_fn,batched=True,batch_size=4)

# clean 
del image_encode_fn, vae


# merge the data
from datasets import concatenate_datasets
for x in text_embedding_data.column_names:
    if x in image_encode_data.column_names:
        # print(x)
        image_encode_data = image_encode_data.remove_columns([x])
precompute_data = concatenate_datasets([text_embedding_data,image_encode_data],axis=1)
# print(precompute_data[0]['model_input'])
# find that the with transform is gone add again
precompute_data = precompute_data.with_transform(functools.partial(preprocess_train,resolution=resolution))
accelerator.wait_for_everyone()



def collate_fn(batch):
    # print(batch[0]['model_input'])
    return {'prompt_embeds':torch.stack([torch.tensor(x['prompt_embeds'] )for x in batch]),
            # 'negative_prompt_embeds':torch.stack([x['negative_prompt_embeds'] for x in batch]),
            'pooled_embeds':torch.stack([torch.tensor(x['pooled_embeds']) for x in batch]),
            # 'negative_pooled_embeds':torch.stack([x['negative_pooled_embeds'] for x in batch]),
            'original_sizes':[x['original_sizes'] for x in batch],
            'crop_top_lefts':[x['crop_top_lefts'] for x in batch],
            'pixel_values':torch.stack([x['pixel_values']for x in batch]),
            'model_input':torch.stack([torch.tensor(x['model_input'])for x in batch])}


data_loader = torch.utils.data.DataLoader(precompute_data, batch_size=2, collate_fn=collate_fn)
# next(iter(data_loader)).keys();


import gc
torch.cuda.empty_cache()
gc.collect()


# dtype = torch.float32
unet = UNet2DConditionModel.from_pretrained(model_name,subfolder='unet').to(device)
# unet is for train 
unet.train();
unet.to(dtype)
accelerator.wait_for_everyone()




from diffusers.schedulers import DDPMScheduler  
noise_scheduler = DDPMScheduler.from_pretrained(model_name,subfolder='scheduler')

optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)

from transformers import get_scheduler
lr_warmup_steps = 1000
gradient_accumulation_steps = 1
max_train_steps = 100000
lr_scheduler = get_scheduler(
    "constant",
    optimizer=optimizer,
    num_warmup_steps=lr_warmup_steps * gradient_accumulation_steps,
    num_training_steps=max_train_steps * gradient_accumulation_steps,
)

num_epoch = 100


# add accelerate
unet, optimizer, data_loader, lr_scheduler = accelerator.prepare(
    unet, optimizer, data_loader, lr_scheduler
)

# compute the additional kwargs & time ids
from torch.functional import F
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from diffusers.utils import load_image, make_image_grid


import time
accelerator.wait_for_everyone()
print('Start training')
for epoch in range(num_epoch):
    save_pretrained_dir = f"/scratch/jt35560/Training_models/{model_name}/{epoch}"
    if accelerator.is_local_main_process:
        os.makedirs(save_pretrained_dir,exist_ok=True)
    accelerator.wait_for_everyone()
    progress = tqdm(data_loader)
    
    for step,batch in enumerate(progress,start=1):
        with accelerator.accumulate(unet):
            original_sizes = batch['original_sizes']
            crop_top_lefts = batch['crop_top_lefts']
            add_time_ids = torch.cat([compute_time_ids(original_size, crop_top_left,weight_dtype=weight_type) for original_size, crop_top_left in zip(original_sizes, crop_top_lefts)])
            
            unet_added_conditions = {"time_ids": add_time_ids}
            prompt_embeds = batch["prompt_embeds"].to(device)
            pooled_prompt_embeds = batch["pooled_embeds"].to(device)
            unet_added_conditions.update({"text_embeds": pooled_prompt_embeds})


            model_input = batch["model_input"].to(device)
            noise = torch.randn_like(model_input).to(device)
            bsz = model_input.shape[0]
            timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=model_input.device
                )
            # print(timesteps)
            # print(len(batch))
            noisy_model_input = noise_scheduler.add_noise(model_input,  noise, timesteps)
            
            model_pred = unet(
                noisy_model_input,
                timesteps,
                prompt_embeds,
                added_cond_kwargs=unet_added_conditions,
                return_dict=False,
            )[0]

            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(model_input, noise, timesteps)
            elif noise_scheduler.config.prediction_type == "sample":
                target = model_input
                model_pred = model_pred - noise
            else:
                raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            # print(loss.dtype)
            
                # loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                # loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
                # loss = loss.mean()
                        
            
            # Gather the losses across all processes for logging (if we use distributed training).
            # avg_loss = accelerator.gather(loss.repeat(bsz)).mean()
            # train_loss += avg_loss.item() / accelerator_config["gradient_accumulation_steps"]
            
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            accelerator.log({"loss":loss.item()}) 
            progress.set_description(f"Epoch: {epoch};loss: {loss.item()}")
        
    if accelerator.is_main_process:
        # validation process
        vae = AutoencoderKL.from_pretrained(
            model_name,
            subfolder="vae",
            torch_dtype=torch.float32,
        ).to(device)
        pipeline = StableDiffusionXLPipeline.from_pretrained(
            model_name,
            vae=vae,
            unet=accelerator.unwrap_model(unet),
            torch_dtype=torch.float32,
        )
        
        pipeline.save_pretrained(f"{save_pretrained_dir}/model/metamaterial_sdxl",push_to_hub=False)
        pipeline = pipeline.to(accelerator.device)
        pipeline.set_progress_bar_config(disable=True)

        # run inference
        generator = torch.Generator(device=accelerator.device)
        generator.manual_seed(int(time.time()))
        pipeline_args = {"prompt": precompute_data[0:16][text_column]}
        images = [
            pipeline(prompt=p, generator=generator, num_inference_steps=50).images[0]
            for p in pipeline_args["prompt"]
        ]
        accelerator.log(
            {
                'validation': [
                    wandb.Image(image, caption=f"{i}: {pipeline_args['prompt'][i]}") for i, image in enumerate(images)
                ]
            })
        image = make_image_grid(images,rows=4,cols=4)
        accelerator.log({"validation_grid":wandb.Image(image)})
        if accelerator.is_local_main_process:
            image.save(f"{save_pretrained_dir}/{epoch}_{step}.png")        
        accelerator.wait_for_everyone() 
        del pipeline, generator
        
        torch.cuda.empty_cache()

                
        # break
        
        
accelerator.wait_for_everyone()
accelerator.end_training()


if accelerator.is_main_process:
    vae = AutoencoderKL.from_pretrained(
                model_name,
                subfolder="vae",
                torch_dtype=torch.float32,
            ).to(device)
    pipeline = StableDiffusionXLPipeline.from_pretrained(
        model_name,
        vae=vae,
        unet=accelerator.unwrap_model(unet),
        torch_dtype=torch.float32,
    )

pipeline.push_to_hub(model_name)
        
    
