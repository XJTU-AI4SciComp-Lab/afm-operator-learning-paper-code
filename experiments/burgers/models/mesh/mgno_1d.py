"""One-dimensional MgNO_NS adaptation; see sources.json and licenses/mgno.txt."""
import torch
from torch import nn

class MgIte(nn.Module):
    def __init__(self, A, S):
        super().__init__()

        self.A = A
        self.S = S

    def forward(self, out):

        if isinstance(out, tuple):
            u, f = out
            u = u + (self.S(f-self.A(u)))
        else:
            f = out
            u = self.S(f)

        out = (u, f)
        return out

class MgIte_init(nn.Module):
    def __init__(self, S):
        super().__init__()

        self.S = S

    def forward(self, f):
        u = self.S(f)
        return (u, f)

class Restrict(nn.Module):
    def __init__(self, Pi=None, R=None, A=None):
        super().__init__()
        self.Pi = Pi
        self.R = R
        self.A = A
    def forward(self, out):
        u, f = out
        if self.A is not None:
            f = self.R(f-self.A(u))
        else:
            f = self.R(f)
        u = self.Pi(u)
        out = (u,f)
        return out

class MgConv(nn.Module):
    def __init__(self, num_iteration, num_channel_u, num_channel_f, padding_mode='zeros', bias=False, use_res=False, elementwise_affine=True, grid_size=256):
        super().__init__()
        self.num_iteration = num_iteration
        self.num_channel_u = num_channel_u
        self.padding_mode = padding_mode

        self.norm_layer_list = nn.ModuleList([])
        for j in range(len(num_iteration)-1):
            self.norm_layer_list.append(nn.LayerNorm([num_channel_u, grid_size//2**j], elementwise_affine=elementwise_affine))

        self.RTlayers = nn.ModuleList()
        for j in range(len(num_iteration)-1):
            self.RTlayers.append(nn.ConvTranspose1d(num_channel_u, num_channel_u, kernel_size=4, stride=2, padding=1, bias=False))

        layers = []
        for l, num_iteration_l in enumerate(num_iteration): #l: l-th layer.   num_iteration_l: the number of iterations of l-th layer
            post_smooth_layers = []
            for i in range(num_iteration_l[0]):
                S = nn.Conv1d(num_channel_f, num_channel_u, kernel_size=3, stride=1, padding=1, bias=bias, padding_mode=padding_mode)
                if l==0 and i==0:
                    layers.append(MgIte_init(S))
                else:
                    A = nn.Conv1d(num_channel_u, num_channel_f, kernel_size=3, stride=1, padding=1, bias=bias, padding_mode=padding_mode)
                    layers.append(MgIte(A, S))
            if not num_iteration_l[1] == 0:
                for i in range(num_iteration_l[1]):
                    S = nn.Conv1d(num_channel_f, num_channel_u, kernel_size=3, stride=1, padding=1, bias=bias, padding_mode=padding_mode)
                    A = nn.Conv1d(num_channel_u, num_channel_f, kernel_size=3, stride=1, padding=1, bias=bias, padding_mode=padding_mode)
                    post_smooth_layers.append(MgIte(A, S))
            else:
                post_smooth_layers.append(nn.Identity())

            setattr(self, 'layer'+str(l), nn.Sequential(*layers))
            setattr(self, 'post_smooth_layer'+str(l), nn.Sequential(*post_smooth_layers))
            if l < len(num_iteration)-1:
                A = nn.Conv1d(num_channel_u, num_channel_f, kernel_size=3, stride=1, padding=1, bias=bias, padding_mode=padding_mode)
                Pi= nn.Conv1d(num_channel_u, num_channel_u, kernel_size=3, stride=2, padding=1, bias=False, padding_mode=padding_mode)
                R = nn.Conv1d(num_channel_f, num_channel_f, kernel_size=3, stride=2, padding=1, bias=False, padding_mode=padding_mode)
                if use_res:
                    layers= [Restrict(Pi, R, A)]
                else:
                    layers= [Restrict(Pi=Pi, R=R)]

    def forward(self, f):
        out_list = [0] * len(self.num_iteration)
        out = f

        for l in range(len(self.num_iteration)):
            out = getattr(self, 'layer'+str(l))(out)
            out_list[l] = out
        # upblock
        for j in range(len(self.num_iteration)-2,-1,-1):
            u, f = out_list[j][0], out_list[j][1]
            u_post = self.norm_layer_list[j](u + self.RTlayers[j](out_list[j+1][0]))
            out = (u_post, f)
            out_list[j] = getattr(self, 'post_smooth_layer'+str(j))(out)

        return out_list[0][0]

class MgNO_NS(nn.Module):
    def __init__(self, num_layer, num_channel_u, num_channel_f, num_classes, num_iteration,
    in_chans=3,  normalizer=None, mlp_hidden_dim=0, output_dim=1, activation='gelu', padding_mode='circular', bias=False, use_res=False, elementwise_affine=True, grid_size=256):
        super().__init__()
        self.num_layer = num_layer
        self.num_channel_u = num_channel_u
        self.num_channel_f = num_channel_f
        self.num_classes = num_classes
        self.num_iteration = num_iteration

        self.conv_list = nn.ModuleList([])
        self.conv_list.append(MgConv(num_iteration, num_channel_u, num_channel_f, padding_mode='circular', bias=bias, use_res=use_res, elementwise_affine=elementwise_affine, grid_size=grid_size))
        for _ in range(num_layer-1):
            self.conv_list.append(MgConv(num_iteration, num_channel_u, num_channel_u, padding_mode='circular', bias=bias, use_res=use_res, elementwise_affine=elementwise_affine, grid_size=grid_size))
        if mlp_hidden_dim:
            self.last_layer = nn.Sequential(nn.Conv1d(num_channel_u, mlp_hidden_dim, kernel_size=1),
            nn.GELU(), nn.Conv1d(mlp_hidden_dim, output_dim, kernel_size=1, bias=False))
        else:
            self.last_layer = nn.Conv1d(num_channel_u, 1, kernel_size=1, stride=1, padding=0, bias=False)

        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        elif activation == 'tanh':
            self.act = nn.Tanh()
        elif activation == 'silu':
            self.act = nn.SiLU()
        else: raise NameError('invalid activation')

    def forward(self, u):
        u_0 = u[:, :1, :]  # only the scalar state is an output residual
        for i in range(self.num_layer):
            u = self.act((self.conv_list[i](u))) #+ self.linear_list[i](u))   u = self.act(self.norm_layer_list[i](self.conv_list[i](u))) #+ self.linear_list[i](u))
        u = self.last_layer(u)
        return u + u_0
