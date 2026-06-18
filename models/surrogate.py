"""
Surrogate Gradient Functions for Spiking Neural Networks

These functions provide differentiable approximations of the non-differentiable
spike generation process, enabling backpropagation through time (BPTT) in SNNs.
"""

import math

import torch
import torch.nn as nn


class SuperSpike(torch.autograd.Function):
    """
    SuperSpike surrogate gradient function
    
    Forward: Heaviside step function (spike generation)
    Backward: Fast sigmoid approximation
    
    Reference: Zenke & Ganguli (2018) "SuperSpike: Supervised Learning in 
               Multilayer Spiking Neural Networks"
    """
    
    scale = 100.0  # Gradient scale parameter
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass: Generate spikes for positive inputs
        
        Args:
            input: Membrane potential relative to threshold
            
        Returns:
            Binary spike tensor (1.0 for spike, 0.0 for no spike)
        """
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: SuperSpike surrogate gradient
        
        Args:
            grad_output: Gradient from downstream layers
            
        Returns:
            Gradient to propagate upstream
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        
        # SuperSpike surrogate: 1 / (scale * |x| + 1)^2
        grad = grad_input / (SuperSpike.scale * torch.abs(input) + 1.0) ** 2
        
        return grad


class FastSigmoid(torch.autograd.Function):
    """
    Fast Sigmoid surrogate gradient function
    
    Forward: Heaviside step function
    Backward: Sigmoid derivative approximation
    
    Reference: Neftci et al. (2019) "Surrogate Gradient Learning in Spiking Neural Networks"
    """
    
    scale = 25.0  # Gradient scale parameter (controls sigmoid steepness)
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass: Generate spikes for positive inputs
        """
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Sigmoid derivative surrogate gradient
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        
        # Fast sigmoid: scale * sigmoid(scale * x) * (1 - sigmoid(scale * x))
        sigmoid_x = torch.sigmoid(FastSigmoid.scale * input)
        grad = grad_input * FastSigmoid.scale * sigmoid_x * (1.0 - sigmoid_x)
        
        return grad


class ATan(torch.autograd.Function):
    """
    Arctangent surrogate gradient function
    
    Forward: Heaviside step function
    Backward: Derivative of scaled arctangent
    
    Reference: Fang et al. (2021) "Incorporating Learnable Membrane Time Constant 
               to Enhance Learning of Spiking Neural Networks"
    """
    
    scale = 10.0  # Gradient scale parameter
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass: Generate spikes for positive inputs
        """
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Arctangent derivative surrogate gradient
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        
        # Arctangent surrogate: scale / (scale^2 * x^2 + 1)
        grad = grad_input * ATan.scale / (ATan.scale ** 2 * input ** 2 + 1.0)
        
        return grad


class PiecewiseLinear(torch.autograd.Function):
    """
    Piecewise linear surrogate gradient function
    
    Forward: Heaviside step function
    Backward: Triangular/rectangular function
    
    Simple and computationally efficient surrogate
    """
    
    gamma = 1.0  # Half-width of the gradient window
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass: Generate spikes for positive inputs
        """
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Piecewise linear surrogate gradient
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        
        # Piecewise linear: 1 - |x| / gamma for |x| < gamma, else 0
        abs_input = torch.abs(input)
        grad = grad_input * torch.clamp(
            1.0 - abs_input / PiecewiseLinear.gamma, min=0.0
        )
        
        return grad


class MultiGaussian(torch.autograd.Function):
    """
    Multi-Gaussian surrogate gradient function
    
    Forward: Heaviside step function
    Backward: Gaussian function centered at threshold
    
    Provides smooth gradient flow around the threshold
    """
    
    sigma = 0.5  # Standard deviation of the Gaussian
    
    @staticmethod
    def forward(ctx, input):
        """
        Forward pass: Generate spikes for positive inputs
        """
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Gaussian surrogate gradient
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        
        # Gaussian surrogate: exp(-x^2 / (2*sigma^2)) / (sqrt(2*pi) * sigma)
        grad = grad_input * torch.exp(
            -input ** 2 / (2 * MultiGaussian.sigma ** 2)
        ) / (math.sqrt(2 * math.pi) * MultiGaussian.sigma)
        
        return grad


class SurrogateGradientModule(nn.Module):
    """
    Wrapper module for surrogate gradient functions
    Allows easier integration into nn.Sequential and other PyTorch constructs
    """
    
    def __init__(self, surrogate_fn=SuperSpike):
        super(SurrogateGradientModule, self).__init__()
        self.surrogate_fn = surrogate_fn.apply
    
    def forward(self, x):
        return self.surrogate_fn(x)


# Convenience functions for easy import
def spike_fn_superspike(x):
    """Generate spikes with SuperSpike surrogate gradient"""
    return SuperSpike.apply(x)


def spike_fn_fastsigmoid(x):
    """Generate spikes with FastSigmoid surrogate gradient"""
    return FastSigmoid.apply(x)


def spike_fn_atan(x):
    """Generate spikes with ATan surrogate gradient"""
    return ATan.apply(x)


def spike_fn_piecewise(x):
    """Generate spikes with PiecewiseLinear surrogate gradient"""
    return PiecewiseLinear.apply(x)


def spike_fn_gaussian(x):
    """Generate spikes with MultiGaussian surrogate gradient"""
    return MultiGaussian.apply(x)

