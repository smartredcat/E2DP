import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from agents.helpers import (cosine_beta_schedule,
                            linear_beta_schedule,
                            vp_beta_schedule,
                            extract,
                            Losses)
from utils.utils import Progress, Silent


class Diffusion(nn.Module):
    def __init__(self, state_dim, action_dim, model, max_action,
                 beta_schedule='linear', n_timesteps=100,
                 loss_type='l2', clip_denoised=True, predict_epsilon=False):
        super(Diffusion, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.model = model
        self.model_frozen = copy.deepcopy(self.model)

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
        first_value = alphas_cumprod[0]
        alphas_cumprod_a1 = [x / first_value for x in alphas_cumprod]
        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
                                        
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

    def p_mean_variance(self, x, t, s, grad=True):
        if grad:
            x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))
        else:
            x_recon = self.predict_start_from_noise(x, t=t, noise=self.model_frozen(x, t, s))

        if self.clip_denoised:
            x_recon.clamp_(-self.max_action, self.max_action)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    # @torch.no_grad()
    def p_sample(self, x, t, s, grad=True):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s, grad=grad)
        noise = torch.randn_like(x)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
    def p2_sample(self,x,t,s):
        b, *_, device = *x.shape, x.device
        noise_pre= self.model(x,t,s)
        #batch_size = x.shape[0]
        #timesteps = torch.full((batch_size,), 1, device=x.device, dtype=torch.long)
        #self.q2_sample(noise_pre,timesteps)
        return noise_pre
    def p3_sample_loop(self,state,shape, verbose=False, return_diffusion=False,circle = 49):
        device = self.betas.device
        batch_size = shape[0]
        x= torch.randn(shape,device=device)
        timesteps = torch.full((batch_size,), self.n_timesteps-1, device=device, dtype=torch.long)
        x2 = self.p2_sample(x, timesteps, state)
        #math.floor(0.5*self.n_timesteps)
        #t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#         for i in range(0,circle): 
#             t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#             x2 = self.q_sample(x2,t)
#             #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#             x2 = self.p2_sample(x2,t,state)
        
#         if circle>0:
#             l = (int)((self.n_timesteps-1)/circle)
#             r=int(self.n_timesteps-1)
#             for i in range(0,circle): 
#                 if r-l>0:
#                     t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
#                     r=r-l
#                 else:
#                     t = torch.randint(0, l, (batch_size,), device=x.device).long()
#                 x2 = self.q_sample(x2,t)
#                 #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#                 x2 = self.p2_sample(x2,t,state)
        if circle>0:
            l = (int)((self.n_timesteps-1)/circle)
            r=int(self.n_timesteps-1)
            for i in range(0,circle): 
                if r-l>0:
                    t=torch.randint(r-l, r,(1,),device=device)
                    t = torch.full((batch_size,), t.item(), device=device, dtype=torch.long) 
                    #t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
                    r=r-l
                
                x2 = self.q2_sample(x2,t)
                #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
                x2 = self.p2_sample(x2,t,state)
        return x2
    # @torch.no_grad()
    def p_sample_loop(self, state, shape, verbose=False, return_diffusion=False):
        device = self.betas.device

        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        if return_diffusion: diffusion = [x]

        progress = Progress(self.n_timesteps) if verbose else Silent()
        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, timesteps, state)

            progress.update({'t': i})

            if return_diffusion: diffusion.append(x)

        progress.close()

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)
        else:
            return x
    
    # @torch.no_gra 
    def p4_sample_loop(self,state,shape, verbose=False, return_diffusion=False,circle = 0):
        device = self.betas.device
        batch_size = shape[0]
        x= torch.randn(shape,device=device)
        timesteps = torch.full((batch_size,), self.n_timesteps-1, device=device, dtype=torch.long)
        x2 = self.p2_sample(x, timesteps, state)
        #math.floor(0.5*self.n_timesteps)
        #t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#         for i in range(0,circle): 
#             t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#             x2 = self.q_sample(x2,t)
#             #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#             x2 = self.p2_sample(x2,t,state)
        
#         if circle>0:
#             l = (int)((self.n_timesteps-1)/circle)
#             r=int(self.n_timesteps-1)
#             for i in range(0,circle): 
#                 if r-l>0:
#                     t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
#                     r=r-l
#                 else:
#                     t = torch.randint(0, l, (batch_size,), device=x.device).long()
#                 x2 = self.q_sample(x2,t)
#                 #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#                 x2 = self.p2_sample(x2,t,state)
        if circle>0:
            l = (int)((self.n_timesteps-1)/circle)
            r=int(self.n_timesteps-1)
            for i in range(0,circle): 
                if r-l>=0:
                    t=torch.randint(r-l, r,(1,),device=device)
                    t = torch.full((batch_size,), t.item(), device=device, dtype=torch.long) 
                    #t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
                    r=r-l
                    x2 = self.q_sample(x2,t)
                    #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
                    x2 = self.p2_sample(x2,t,state)
        return x2
    def ploop_sample_loop(self,state,shape, verbose=False, return_diffusion=False,circle = 3):
        device = self.betas.device
        batch_size = shape[0]
        x= torch.randn(shape,device=device)
        timesteps = torch.full((batch_size,), self.n_timesteps-1, device=device, dtype=torch.long)
        x2 = self.p2_sample(x, timesteps, state)
        #math.floor(0.5*self.n_timesteps)
        #t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#         for i in range(0,circle): 
#             t = torch.randint(0, self.n_timesteps-2, (batch_size,), device=x.device).long()
#             x2 = self.q_sample(x2,t)
#             #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#             x2 = self.p2_sample(x2,t,state)
        
#         if circle>0:
#             l = (int)((self.n_timesteps-1)/circle)
#             r=int(self.n_timesteps-1)
#             for i in range(0,circle): 
#                 if r-l>0:
#                     t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
#                     r=r-l
#                 else:
#                     t = torch.randint(0, l, (batch_size,), device=x.device).long()
#                 x2 = self.q_sample(x2,t)
                #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
#                 x2 = self.p2_sample(x2,t,state)
        #a=self.n_timesteps
        if circle>0:
#             for i in range(0,circle): 
#                 #t=torch.randint(r-l, r,(1,),device=device)
#                 #t = torch.full((batch_size,), t.item(), device=device, dtype=torch.long) 
#                 #t = torch.randint(r-l, r, (batch_size,), device=x.device).long()
            #t = torch.full((batch_size,), self.n_timesteps/2.0, device=device, dtype=torch.long)
            t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
#                 #r=r-l
#                 x2 = self.q_sample(x2,t)
#                 #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
            #x2 = self.p2_sample(x2,t,state) 
            #t = torch.full((batch_size,), 1, device=device, dtype=torch.long)
            x2 = self.q_sample(x2,t)
        #timesteps = torch.full((batch_size,), self.n_timesteps-100, device=device, dtype=torch.long)
            x2 = self.p2_sample(x2,t,state)
        return x2
    def sample(self, state, *args, **kwargs):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        action = self.ploop_sample_loop(state, shape, *args, **kwargs)
        return action.clamp_(-self.max_action, self.max_action)

    def guided_sample(self, state, q_fun, start=0.2, verbose=False, return_diffusion=False):
        device = self.betas.device
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        x = torch.randn(shape, device=device)
        i_start = self.n_timesteps * start

        if return_diffusion: diffusion = [x]

        def guided_p_sample(x, t, s, fun):
            b, *_, device = *x.shape, x.device
            with torch.no_grad():
                model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s)
            noise = torch.randn_like(x)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))

            # Involve Function Guidance
            a = model_mean.clone().requires_grad_(True)
            q_value = fun(s, a)
            # q_value = q_value / q_value.abs().mean().detach()  # normalize q
            grads = torch.autograd.grad(outputs=q_value, inputs=a, create_graph=True, only_inputs=True)[0].detach()
            return (model_mean + model_log_variance * grads) + nonzero_mask * (0.5 * model_log_variance).exp() * noise

        progress = Progress(self.n_timesteps) if verbose else Silent()
        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            if i <= i_start:
                x = guided_p_sample(x, timesteps, state, q_fun)
            else:
                with torch.no_grad():
                    x = self.p_sample(x, timesteps, state)

            progress.update({'t': i})

            if return_diffusion: diffusion.append(x)

        progress.close()

        x = x.clamp_(-self.max_action, self.max_action)

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1).clamp_(-self.max_action, self.max_action)
        else:
            return x

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample
    def q2_sample(self, x_start, t, noise=None): #x1->xt
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sample = (
                extract(self.sqrt_alphas_cumprod_a1, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod_a1, t, x_start.shape) * noise
        )

        return sample
    
    def ql_sample(self, x_start, t, noise=None): #x1->xt
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sample = (
                extract(self.lsqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.lsqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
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
    def p2_losses(self, x_start, state, t, weights=1.0):
        noise = torch.randn_like(x_start)
        batch_size = len(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        #不是和x0 是x西大
        t2 = torch.full((batch_size,), 1, device=x_start.device, dtype=torch.long)
        x_noisy_xida = self.q_sample(x_start=x_start, t=t2, noise=noise)
        x_recon = self.model(x_noisy, t, state)
        t3 = torch.randint(1, self.n_timesteps-1, (batch_size,), device=x_start.device).long()
        x_noisy_2 = self.q_sample(x_start=x_start, t=t3, noise=noise)
        x_recon2 = self.model(x_noisy_2, t3, state)
        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            loss = self.loss_fn(x_recon,x_start, weights)+self.loss_fn(x_recon2,x_start, weights)
        return loss
    def p4_losses(self, x_start, state, t, weights=1.0):#不一样的训练5拿过来的
        noise = torch.randn_like(x_start)
        batch_size = len(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
#         t3_list=[]
#         for i in range(batch_size):
#             up = t[i].item()
#             t3_i= torch.randint(1,up+1,(1,),device =x_start.device).long()
#             t3_list.append(t3_i)
            
#         t3 = torch.cat(t3_list)
        
        t3 = torch.randint(0, self.n_timesteps-1, (batch_size,), device=x_start.device).long()
#         t3=torch.randint(0, self.n_timesteps-1,(1,),device=x_start.device)
#         t3 = torch.full((batch_size,), t3.item(), device=x_start.device, dtype=torch.long) 
        x_noisy_2 = self.q_sample(x_start=x_start, t=t3, noise=noise)
        #t2 = torch.randint(1, 2, (batch_size,), device=x_start.device).long()
        #x_noisy_xida = self.q_sample(x_start=x_start, t=t2, noise=noise)#x1ground truth
        x_recon = self.model(x_noisy, t, state)
         
        x_recon2=self.model(x_noisy_2, t3, state)
        
        
        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            #loss = self.loss_fn(x_recon, x_start, weights)+self.loss_fn(x_start ,x_recon2, weights)
            loss = self.loss_fn(x_recon, x_start, weights)+self.loss_fn(x_recon2 ,x_start, weights)
        return loss
    def p3_losses(self, x_start, state, t,ta, weights=1.0):#不一样的训练5拿过来的
        noise = torch.randn_like(x_start)
        batch_size = len(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        #t3 = torch.randint(1, self.n_timesteps-1, (batch_size,), device=x_start.device).long()
        t3 = torch.full((batch_size,), ta, device=x_start.device, dtype=torch.long) 
        x_noisy_2 = self.q_sample(x_start=x_start, t=t3, noise=noise)
        #t2 = torch.randint(1, 2, (batch_size,), device=x_start.device).long()
        #x_noisy_xida = self.q_sample(x_start=x_start, t=t2, noise=noise)#x1ground truth
        x_recon = self.model(x_noisy, t, state)
         
        x_recon2=self.model(x_noisy_2, t3, state)
        
        
        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            #loss = self.loss_fn(x_recon, x_start, weights)+self.loss_fn(x_start ,x_recon2, weights)
            loss = self.loss_fn(x_recon, x_start, weights)+self.loss_fn(x_recon2 ,x_start, weights)
        return loss
    def pf_losses(self, x_start, state, t, weights=1.0):
        noise = torch.randn_like(x_start)
        batch_size = len(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        #不是和x0 是x西大
        #t2 = torch.full((batch_size,), 1, device=x_start.device, dtype=torch.long)
        #x_noisy_xida = self.q_sample(x_start=x_start, t=t2, noise=noise)
        x_recon = self.model(x_noisy, t, state)
        #t3 = torch.randint(1, self.n_timesteps-1, (batch_size,), device=x_start.device).long()
        #x_noisy_2 = self.q_sample(x_start=x_start, t=t3, noise=noise)
        #x_recon2 = self.model(x_noisy_2, t3, state)
        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            #loss = self.loss_fn(x_recon,x_start, weights)+self.loss_fn(x_recon2,x_start, weights)
            loss = self.loss_fn(x_recon,x_start, weights)
        return loss
    def loss(self, x, state, weights=1.0):
        batch_size = len(x)
        #t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        t = torch.full((batch_size,), self.n_timesteps-1, device=x.device, dtype=torch.long)
        #t=torch.randint(1, self.n_timesteps,(1,),device=x.device).long()
        #ta = t.item()
        #t = torch.full((batch_size,), t.item(), device=x.device, dtype=torch.long)
        return self.p4_losses(x, state, t,weights)

    def forward(self, state, *args, **kwargs):
        return self.sample(state, *args, **kwargs)

    def step_frozen(self):
        for param, target_param in zip(self.model.parameters(), self.model_frozen.parameters()):
            target_param.data.copy_(param.data)

    def sample_t_middle(self, state):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        device = self.betas.device

        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        t = np.random.randint(0, int(self.n_timesteps*0.2))
        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, timesteps, state, grad=(i == t))
        action = x
        return action.clamp_(-self.max_action, self.max_action)

    def sample_t_last(self, state):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        device = self.betas.device

        x = torch.randn(shape, device=device)
        cur_T = np.random.randint(int(self.n_timesteps * 0.8), self.n_timesteps)
        for i in reversed(range(0, cur_T)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            if i != 0:
                with torch.no_grad():
                    x = self.p_sample(x, timesteps, state)
            else:
                x = self.p_sample(x, timesteps, state)

        action = x
        return action.clamp_(-self.max_action, self.max_action)

    def sample_last_few(self, state):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        device = self.betas.device

        x = torch.randn(shape, device=device)
        nest_limit = 5
        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            if i >= nest_limit:
                with torch.no_grad():
                    x = self.p_sample(x, timesteps, state)
            else:
                x = self.p_sample(x, timesteps, state)

        action = x
        return action.clamp_(-self.max_action, self.max_action)

