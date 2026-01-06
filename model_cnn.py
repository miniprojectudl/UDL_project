import torch.nn as nn
import torch

class BCNN(nn.Module):

    # convolution(32 convolution kernels, 4x4 kernel size)-relu-convolution-relu-max pooling (2x2)
    # dropout(0.5)
    # dense(128)-relu
    # dropout(0.25)-dense(10)
    # softmax

    def __init__(self, conv_channels=32, kernel_size=4, pool_size=2, fc1_units=128, drop1=0.25, drop2=0.5):
        super(BCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=conv_channels, kernel_size=kernel_size)
        self.conv2 = nn.Conv2d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=kernel_size)
        self.fc1 = nn.Linear(in_features=conv_channels * 11 * 11, out_features=fc1_units)
        self.fc2 = nn.Linear(in_features=fc1_units, out_features=10)
        self.pool_size = pool_size
        self.drop1 = drop1
        self.drop2 = drop2

    def forward(self, x):
        x = nn.ReLU()(self.conv1(x))
        x = nn.ReLU()(self.conv2(x))
        x = nn.MaxPool2d(kernel_size=self.pool_size)(x)
        x = nn.Dropout(self.drop1)(x)
        x = nn.Flatten()(x)
        x = nn.ReLU()(self.fc1(x))
        x = nn.Dropout(self.drop2)(x)
        x = self.fc2(x)
        x = nn.Softmax(dim=1)(x)
        return x
    

class BCNN_feature_extractor(nn.Module):

    def __init__(self, conv_channels=32, kernel_size=4, pool_size=2, fc1_units=128, drop1=0.25, drop2=0.5):
        super(BCNN_feature_extractor, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=conv_channels, kernel_size=kernel_size)
        self.conv2 = nn.Conv2d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=kernel_size)
        self.fc1 = nn.Linear(in_features=conv_channels * 11 * 11, out_features=fc1_units)
        self.fc2 = nn.Linear(in_features=fc1_units, out_features=10)
        self.pool_size = pool_size
        self.drop1 = drop1
        self.drop2 = drop2

    def forward(self, x):
        x = nn.ReLU()(self.conv1(x))
        x = nn.ReLU()(self.conv2(x))
        x = nn.MaxPool2d(kernel_size=self.pool_size)(x)
        x = nn.Dropout(self.drop1)(x)
        x = nn.Flatten()(x)
        x = nn.ReLU()(self.fc1(x))
        x = nn.Dropout(self.drop2)(x)
        # x = self.fc2(x)
        # x = nn.Softmax(dim=1)(x)
        return x
    

class Analytic_model(nn.Module):

    def __init__(self, sigma_c, sigma_d, M_w, weights_file='feature_extractor.pth'):
        super(Analytic_model, self).__init__()
        self.feature_extractor = BCNN_feature_extractor()
        self.feature_extractor.load_state_dict(torch.load(weights_file))
        self.sigma_c = sigma_c
        self.sigma_d = sigma_d
        self.M_w = M_w
        self.M_post = None  # to be set later
        self.K = None # we will use it later for variance calculations

    def update_device(self, device):
        self.feature_extractor = self.feature_extractor.to(device)
        self.M_post = self.M_post.to(device)
        self.K = self.K.to(device)
        self.sigma_d = self.sigma_d.to(device)
        self.M_w = self.M_w.to(device)
        self.sigma_c = self.sigma_c.to(device)

    def forward(self, x):
        features = self.feature_extractor(x)
        outputs = features @ self.M_post
        return outputs
    
class MFVI_model(nn.Module):

    def __init__(self, s_sq, sigma_sq, weights_file='feature_extractor.pth'):
        super(MFVI_model, self).__init__()
        self.feature_extractor = BCNN_feature_extractor()
        self.feature_extractor.load_state_dict(torch.load(weights_file))
        self.s_sq = s_sq
        self.sigma_sq = sigma_sq
        self.M_post = None # to be set later
        self.diag_sigma_post = None # to be set later

    def update_device(self, device):
        self.feature_extractor = self.feature_extractor.to(device)
        self.M_post = self.M_post.to(device)
        self.diag_sigma_post = self.diag_sigma_post.to(device)


    def forward(self, x):
        features = self.feature_extractor(x)
        outputs = features @ self.M_post
        return outputs