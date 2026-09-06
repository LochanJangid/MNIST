import torch


def build_model(layers):
    """
        Build the MLP (torch.nn.Sequential) here with the same stracture 
        so we don't need to worry about its strcture in multiple codes.
    """
    modules = []
    for i in range(len(layers) - 2):
        modules += [torch.nn.Linear(layers[i], layers[i + 1]), torch.nn.Tanh()]
    modules.append(torch.nn.Linear(layers[-2], layers[-1]))
    return torch.nn.Sequential(*modules)