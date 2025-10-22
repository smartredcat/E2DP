# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from agents.helpers import (cosine_beta_schedule,
                            linear_beta_schedule,
                            vp_beta_schedule,
                            extract,
                            Losses)
from utils.utils import Progress, Silent


class Diffusion(nn.Module):
    def __init__(self, state_dim, action_dim, model, max_action,
                 beta_schedule='linear', n_timesteps=1000,
                 loss_type='l2', clip_denoised=True, predict_epsilon=False):
        super(Diffusion, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.model = model

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(n_timesteps)
        lbetas = linear_beta_schedule(n_timesteps)
        lalphas = 1. - lbetas
        lalphas_cumprod = torch.cumprod(lalphas, axis=0)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        alphas_cumprod_p = torch.cat([torch.ones(1), alphas_cumprod[1:]])
        first_value = alphas_cumprod[0]
        alphas_cumprod_a1 = [x / first_value for x in alphas_cumprod]
        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
        std = alphas_cumprod_p/(1.-alphas_cumprod_p)
        u1=torch.sqrt(alphas_cumprod_p)/(1-alphas_cumprod_p)
        u2=torch.sqrt(alphas[0])/betas[0]               
        self.register_buffer('std',std)
        self.register_buffer('u1',u1)
        self.register_buffer('u2',u2)
        self.register_buffer('lbetas', lbetas)
        self.register_buffer('lalphas_cumprod', lalphas_cumprod)
        self.register_buffer('lsqrt_one_minus_alphas_cumprod', torch.sqrt(1. - lalphas_cumprod))
        self.register_buffer('lsqrt_alphas_cumprod', torch.sqrt(lalphas_cumprod))
                                        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
       # self.register_buffer('one_minus_alphas_cumprod_a1', (1. - alphas_cumprod_a1))
        self.register_buffer('one_minus_alphas_cumprod_a1', torch.tensor([1. - x for x in alphas_cumprod_a1]))
        self.register_buffer('sqrt_one_minus_alphas_cumprod_a1', torch.sqrt(torch.tensor([1. - x for x in alphas_cumprod_a1])))
       # self.register_buffer('sqrt_alphas_cumprod_a1', torch.sqrt(alphas_cumprod_a1))
        self.register_buffer('sqrt_alphas_cumprod_a1', torch.sqrt(torch.tensor(alphas_cumprod_a1, dtype=torch.float32)))
        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        ## log calculation clipped because the posterior variance
        ## is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped',
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                             betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.loss_fn = Losses[loss_type]()

    # ------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        '''
            if self.predict_epsilon, model output is (scaled) noise;
            otherwise, model predicts x0 directly
        '''
        if self.predict_epsilon:
            return (
                    extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                    extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, s):
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))

        if self.clip_denoised:
            x_recon.clamp_(-self.max_action, self.max_action)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    # @torch.no_grad()
    def p_sample(self, x, t, s):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s)
        noise = torch.randn_like(x)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    # @torch.no_grad()
    
    def p2_sample(self,x,t,s):
        b, *_, device = *x.shape, x.device
        noise_pre= self.model(x,t,s)
#         batch_size = x.shape[0]
#         timesteps = torch.full((batch_size,), 1, device=x.device, dtype=torch.long) self.ql_sample(noise_pre,timesteps)
        return noise_pre
   
    
        return x2

    # @torch.no_grad()
   
        return x2
    def p_sample_loop(self, state, shape, verbose=False, return_diffusion=False):
        device = self.betas.device
        batch_size = shape[0]
        x = torch.randn(shape, device=device)
        noise=torch.randn(shape, device=device)
        timesteps = torch.full((batch_size,), self.n_timesteps-1, device=device, dtype=torch.long)
        x_0 = self.model(x,timesteps,state)
        
        mean = (
                (extract(self.u1, timesteps, x.shape) * x +
                self.u2* x_0)*(1./(extract(self.std, timesteps, x.shape)+1./self.betas[0]))
        )
        variance = torch.sqrt(1./(extract(self.std, timesteps, x.shape)+1./self.betas[0]))*noise
        x1=mean+variance
        t = torch.full((batch_size,), 1., device=device, dtype=torch.long)
        x0=self.model(x1,t,state)
        return x0
    def sample(self, state, *args, **kwargs):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        action = self.p_sample_loop(state, shape, *args, **kwargs)
        return action.clamp_(-self.max_action, self.max_action)

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sample = (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
        return sample

  
    def p_losses(self, x_start, state, t, weights=1.0):
        noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        x_recon = self.model(x_noisy, t, state)

        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            loss = self.loss_fn(x_recon, x_start, weights)

        return loss

    def loss(self, x, state, weights=1.0):
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        #t = torch.full((batch_size,), self.n_timesteps-1, device=x.device, dtype=torch.long)
        return self.p_losses(x, state, t, weights)


    def forward(self, state, *args, **kwargs):
        return self.sample(state, *args, **kwargs)

